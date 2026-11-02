import torch
import torch.nn as nn
import math

# =========================================================
# MMD LOSS (Eq. 9, f2)
# =========================================================
def pairwise_sq_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    x: [N, D]
    y: [M, D]
    returns: [N, M] squared Euclidean distances
    """
    x_norm = (x ** 2).sum(dim=1, keepdim=True)  # [N, 1]
    y_norm = (y ** 2).sum(dim=1, keepdim=True).T  # [1, M]
    dist = x_norm + y_norm - 2.0 * (x @ y.T)
    return torch.clamp(dist, min=0.0)

def estimate_rbf_bandwidth(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Median heuristic for Gaussian kernel bandwidth.
    Returns sigma^2.
    """
    combined = torch.cat([x, y], dim=0)
    dist = pairwise_sq_distances(combined, combined)
    nonzero = dist[dist > 0]

    if nonzero.numel() == 0:
        sigma_sq = torch.tensor(1.0, device=x.device, dtype=x.dtype)
    else:
        sigma_sq = nonzero.median().detach()

    return torch.clamp(sigma_sq, min=1e-6)

def gaussian_kernel(x: torch.Tensor, y: torch.Tensor, sigma_sq: torch.Tensor) -> torch.Tensor:
    dist = pairwise_sq_distances(x, y)
    return torch.exp(-dist / (2.0 * sigma_sq))

def mmd_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Gaussian-kernel MMD^2.

    x: source terminal CNN features after flattening   [Ns, D]
    y: target reconstructed MFC features               [Nt, D]
    """
    sigma_sq = estimate_rbf_bandwidth(x, y)

    k_xx = gaussian_kernel(x, x, sigma_sq)
    k_yy = gaussian_kernel(y, y, sigma_sq)
    k_xy = gaussian_kernel(x, y, sigma_sq)

    mmd2 = k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()
    return torch.clamp(mmd2, min=0.0)

# =========================================================
# HELPERS
# =========================================================
def cycle_next(iterator, loader):
    """
    Keeps cycling through a loader if source and target have different lengths.
    """
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)
    return batch, iterator

# =========================================================
# TRAIN / VALIDATE
# =========================================================
def train_one_epoch(
        model,
        source_loader,
        target_loader,
        optimizer,
        device,
        kappa1=1.0,
        kappa2=0.1,
        kappa3=1.0,
):
    """
    model: DNN
    source_loader: batches of labeled source data
    target_loader: batches of target data plus first-cycle mask
    optimizer: Adam
    device: CPU or GPU

    kappa1, kappa2, kappa3: weights of the three loss terms from Eq. (9)

    Eq. (9):
        J = k1*f1 + k2*f2 + k3*f3

    f1 = source supervised MSE
    f2 = MMD(source_flat, target_mfc)
    f3 = first-cycle target MSE to 1
    """

    model.train()
    mse = nn.MSELoss()

    total_loss = 0.0
    total_f1 = 0.0
    total_f2 = 0.0
    total_f3 = 0.0

    source_sse = 0.0
    source_count = 0
    step_count = 0

    # iterators for source and target loaders
    #runs for the larger number of batches, and recycle the shorter loader if needed
    src_iter = iter(source_loader)
    tgt_iter = iter(target_loader)
    num_steps = max(len(source_loader), len(target_loader))

    for _ in range(num_steps):
        # each loop iter 1 src, 1 tgt
        (x_source, y_source), src_iter = cycle_next(src_iter, source_loader)
        (x_target, first_cycle_mask), tgt_iter = cycle_next(tgt_iter, target_loader)

        # move tensors to CPU/GPU
        x_source = x_source.to(device)
        y_source = y_source.to(device)

        x_target = x_target.to(device)
        # first cycle mask for f3 check
        first_cycle_mask = first_cycle_mask.to(device).view(-1)

        # forward pass
        source_out = model(x_source, domain="S")
        target_out = model(x_target, domain="T")

        #LOSS COMPUTATION

        # f1: source supervised MSE
        f1 = mse(source_out["soh_hat"], y_source)

        # f2: MMD between source terminal CNN features and target MFC output
        f2 = mmd_loss(source_out["flat"], target_out["mfc_output"])

        # f3: first-cycle target samples forced toward label 1
        if first_cycle_mask.any():
            target_first_pred = target_out["soh_hat"][first_cycle_mask]
            target_first_true = torch.ones_like(target_first_pred)
            f3 = mse(target_first_pred, target_first_true)
        else:
            f3 = torch.zeros((), device=device)

        loss = kappa1 * f1 + kappa2 * f2 + kappa3 * f3

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Batch results for epoch averages
        batch_size_source = x_source.size(0)
        total_loss += loss.item() * batch_size_source
        total_f1 += f1.item() * batch_size_source
        total_f2 += f2.item() * batch_size_source
        total_f3 += f3.item() * batch_size_source

        # RMSE parameters
        source_sse += ((source_out["soh_hat"] - y_source) ** 2).sum().item()
        source_count += y_source.numel()
        step_count += batch_size_source

    metrics = {
        "loss": total_loss / step_count,
        "f1": total_f1 / step_count,
        "f2": total_f2 / step_count,
        "f3": total_f3 / step_count,
        "source_rmse": math.sqrt(source_sse / source_count),
    }
    return metrics

@torch.no_grad()
def source_val(model, source_val_loader, device):
    """
    Validation is done on labeled source validation samples.
    The paper states source samples are split into train/validation.

    Returns:
        source MSE and RMSE.
    """
    model.eval()
    mse = nn.MSELoss(reduction="sum")

    total_sse = 0.0
    total_count = 0

    for x_source, y_source in source_val_loader:
        x_source = x_source.to(device)
        y_source = y_source.to(device)

        source_out = model(x_source, domain="S")
        total_sse += mse(source_out["soh_hat"], y_source).item()
        total_count += y_source.numel()

    mean_mse = total_sse / total_count
    rmse = math.sqrt(mean_mse)

    return {
        "source_mse": mean_mse,
        "source_rmse": rmse,
    }

def train_student_one_epoch(
    model,
    source_loader,
    target_loader,
    optimizer,
    device,
    kappa1=1.0,
    kappa2=0.05,
    kappa3=0.2,
    beta_kd=0.5
):
    """
    Student objective:

        J = k1*f1 + k2*f2 + k3*f3 + lambda_kd*f4

    f1 = labeled source SOH MSE
    f2 = source-target MMD
    f3 = target first-cycle anchor
    f4 = student vs retained swarm prediction
    """

    model.train()
    mse = nn.MSELoss()

    total_loss = 0.0
    total_f1 = 0.0
    total_f2 = 0.0
    total_f3 = 0.0
    total_f4 = 0.0
    total_base_loss = 0.0
    total_kd_loss = 0.0

    source_sse = 0.0
    source_count = 0
    step_count = 0

    src_iter = iter(source_loader)
    tgt_iter = iter(target_loader)

    num_steps = max(
        len(source_loader),
        len(target_loader),
    )

    for _ in range(num_steps):

        # -----------------------------
        # Source batch
        # -----------------------------
        (
            x_source,
            y_source,
        ), src_iter = cycle_next(
            src_iter,
            source_loader,
        )

        # -----------------------------
        # Target batch + teacher output
        # -----------------------------
        (
            x_target,
            first_cycle_mask,
            teacher_mean,
        ), tgt_iter = cycle_next(
            tgt_iter,
            target_loader,
        )

        x_source = x_source.to(device)
        y_source = y_source.to(device)

        x_target = x_target.to(device)

        first_cycle_mask = (
            first_cycle_mask
            .to(device)
            .view(-1)
        )

        teacher_mean = (
            teacher_mean
            .to(device)
            .view(-1, 1)
        )

        # -----------------------------
        # Forward
        # -----------------------------
        source_out = model(
            x_source,
            domain="S",
        )

        target_out = model(
            x_target,
            domain="T",
        )

        # -----------------------------
        # f1: hard/source loss
        # -----------------------------
        f1 = mse(
            source_out["soh_hat"],
            y_source,
        )

        # -----------------------------
        # f2: domain alignment
        # -----------------------------
        f2 = mmd_loss(
            source_out["flat"],
            target_out["mfc_output"],
        )

        # -----------------------------
        # f3: first-cycle anchor
        # -----------------------------
        if first_cycle_mask.any():

            target_first_pred = (
                target_out["soh_hat"]
                [first_cycle_mask]
            )

            target_first_true = torch.ones_like(
                target_first_pred
            )

            f3 = mse(
                target_first_pred,
                target_first_true,
            )

        else:
            f3 = torch.zeros(
                (),
                device=device,
            )

        # -----------------------------
        # f4: knowledge distillation
        # -----------------------------
        f4 = mse(
            target_out["soh_hat"],
            teacher_mean,
        )

        # -----------------------------
        # Total student loss
        # -----------------------------
        base_loss = (
                kappa1 * f1
                + kappa2 * f2
                + kappa3 * f3
        )

        kd_loss = f4

        loss = (
                beta_kd * base_loss
                + (1.0 - beta_kd) * kd_loss
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size_source = x_source.size(0)

        total_loss += (
            loss.item()
            * batch_size_source
        )

        total_f1 += (
            f1.item()
            * batch_size_source
        )

        total_f2 += (
            f2.item()
            * batch_size_source
        )

        total_f3 += (
            f3.item()
            * batch_size_source
        )

        total_f4 += (
            f4.item()
            * batch_size_source
        )

        total_base_loss += (
                base_loss.item()
                * batch_size_source
        )

        total_kd_loss += (
                kd_loss.item()
                * batch_size_source
        )

        source_sse += (
            (
                source_out["soh_hat"]
                - y_source
            ) ** 2
        ).sum().item()

        source_count += y_source.numel()
        step_count += batch_size_source

    return {
        "loss": total_loss / step_count,
        "base_loss": total_base_loss / step_count,
        "kd_loss": total_kd_loss / step_count,
        "f1": total_f1 / step_count,
        "f2": total_f2 / step_count,
        "f3": total_f3 / step_count,
        "f4_kd": total_f4 / step_count,
        "source_rmse": math.sqrt(
            source_sse / source_count
        ),
    }
