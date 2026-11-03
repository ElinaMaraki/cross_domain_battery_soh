"""Mirror train_nasa_student using the saved NASA-to-Oxford retained swarm.

All NASA batteries provide labeled source data. All eight Oxford cells provide
target curves and one fresh-cycle anchor per cell, as in train_cross_swarm.
Teacher targets are the saved y_pred_mean_retained values. Oxford SOH is used
only for evaluation after restoring the best NASA-validation checkpoint.

The existing student loss is beta_kd * base_loss + (1 - beta_kd) * kd_loss.
The selected configuration uses beta_kd=0.25 (75% distillation weight). This script never trains or changes the saved swarm.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.teacher import load_teacher_predictions
from src.utils.reproducibility import set_seed
from src.data.cross_dataset_builder import (
    NASA_METADATA_PATH,
    OXFORD_MAT_PATH,
    build_cross_dataset,
    summarize_cross_dataset,
)
from src.models.student_dnn import TinyAdaptStudent, count_trainable_parameters
from src.training.dataloaders import SourceDataset, StudentTargetDataset, split_source_train_val
from src.training.train import source_val, train_student_one_epoch
from src.utils.metrics import regression_error_metrics

DEFAULT_TEACHER_CSV = (
    PROJECT_ROOT / "runs" / "cross" / "swarm"
    / "swarm_nasa_to_oxford_all_cells_N_100_v3p5_4p0_dv0p01_k1_1p0_k2_0p05_k3_0p2_split42_seed42"
    / "swarm_predictions.csv"
)
STUDENT_MODELS_DIR = PROJECT_ROOT / "runs" / "cross" / "students"
SAMPLE_COLUMNS = ["cell_id", "cycle_name", "cycle_number", "SOH"]


def run_cross_student(
    seed: int = 45,
    source_split_seed: int = 42,
    teacher_csv: str | Path = DEFAULT_TEACHER_CSV,
    learning_rate: float = 1e-3,
    batch_size: int = 20,
    kappa1: float = 1.0,
    kappa2: float = 0.05,
    kappa3: float = 0.2,
    beta_kd: float = 0.25,
    min_epochs: int = 80,
    max_epochs: int = 200,
    early_stopping_epochs: int = 30,
    min_delta: float = 1e-4,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
    mat_path: str | Path = OXFORD_MAT_PATH,
    metadata_path: str | Path = NASA_METADATA_PATH,
    output_dir: str | Path = STUDENT_MODELS_DIR,
    save_outputs: bool = True,
    save_checkpoint: bool = True,
    verbose: bool = True,
) -> dict:
    """Train the same tiny student on NASA source and all Oxford teacher targets.

This mirrors the NASA student's optimizer, training loss, source split ratio,
and source-only checkpoint/early-stopping rule. The full Oxford target set is
used for adaptation and post-training evaluation, matching the cross swarm's
transductive experiment. No chronological holdout or fixed cycle window is used.
"""
    if not 1 <= min_epochs <= max_epochs:
        raise ValueError("Require 1 <= min_epochs <= max_epochs.")
    if batch_size < 1 or early_stopping_epochs < 1:
        raise ValueError("batch_size and early_stopping_epochs must be positive.")
    if not np.isfinite(beta_kd) or not 0 <= beta_kd <= 1:
        raise ValueError("beta_kd must be between 0 and 1.")
    teacher_csv = Path(teacher_csv)
    if not teacher_csv.is_file():
        raise FileNotFoundError(f"Teacher CSV not found:\n{teacher_csv}")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    beta_tag = str(beta_kd).replace(".", "p")
    output_dir = Path(output_dir) / f"beta_kd_{beta_tag}" / f"seed_{seed}"
    paths = {
        "checkpoint": output_dir / "tiny_student.pt",
        "history": output_dir / "training_history.csv",
        "predictions": output_dir / "target_predictions.csv",
        "teacher_diagnostic": output_dir / "teacher_target_diagnostic.csv",
        "summary": output_dir / "student_summary.csv",
        "per_cell_metrics": output_dir / "per_cell_metrics.csv",
    }

    data = build_cross_dataset(
        mat_path=mat_path, metadata_path=metadata_path,
        v_min=v_min, v_max=v_max, delta_v=delta_v,
    )
    dataset_summary = summarize_cross_dataset(data)
    x_source_all, y_source_all = data["x_source"], data["y_source"]
    x_target_all = data["x_target"]
    first_cycle_mask = data["target_first_cycle_mask"]
    tgt_df = data["tgt_df"].copy().reset_index(drop=True)

    # Reuse the NASA student's sample-key alignment and retained teacher mean.
    # StudentTargetDataset exposes curves, anchor masks and teacher predictions,
    # never the Oxford SOH column from tgt_df.
    teacher_mean = load_teacher_predictions(teacher_csv, tgt_df)
    if teacher_mean.shape != (len(x_target_all), 1) or not torch.isfinite(teacher_mean).all():
        raise ValueError("Every Oxford target must have one finite retained teacher prediction.")

    x_train, y_train, x_val, y_val = split_source_train_val(
        x_source_all, y_source_all, train_ratio=2.0 / 3.0, seed=source_split_seed,
    )
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("NASA source must provide nonempty training and validation splits.")
    source_train_loader = DataLoader(
        SourceDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False,
    )
    source_val_loader = DataLoader(
        SourceDataset(x_val, y_val), batch_size=batch_size, shuffle=False, drop_last=False,
    )
    target_train_loader = DataLoader(
        StudentTargetDataset(x_target_all, first_cycle_mask, teacher_mean),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )

    model = TinyAdaptStudent(
        in_channels=1, feature_dim=32, adapter_hidden_dim=16,
    ).to(device)
    num_parameters = count_trainable_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if verbose:
        print("Device:", device)
        print("Teacher CSV:", teacher_csv)
        print("Dataset summary:", dataset_summary)
        print("NASA train / validation:", len(x_train), "/", len(x_val))
        print("Oxford target:", tuple(x_target_all.shape), "teacher:", tuple(teacher_mean.shape))
        print("Target adaptation: all eight Oxford cells, one fresh-cycle anchor per cell")
        print(f"Student loss weights: base={beta_kd:g}, KD={1.0 - beta_kd:g}")
        print("Student trainable parameters:", num_parameters)

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state_dict = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        train_metrics = train_student_one_epoch(
            model=model, source_loader=source_train_loader, target_loader=target_train_loader,
            optimizer=optimizer, device=device,
            kappa1=kappa1, kappa2=kappa2, kappa3=kappa3, beta_kd=beta_kd,
        )
        # Oxford SOH and teacher accuracy never participate in checkpoint selection.
        val_metrics = source_val(model, source_val_loader, device)
        val_rmse = val_metrics["source_rmse"]
        history.append({
            "epoch": epoch, "train_loss": train_metrics["loss"],
            "base_loss": train_metrics["base_loss"], "kd_loss": train_metrics["kd_loss"],
            "f1": train_metrics["f1"], "f2": train_metrics["f2"],
            "f3": train_metrics["f3"], "f4_kd": train_metrics["f4_kd"],
            "source_train_rmse": train_metrics["source_rmse"], "source_val_rmse": val_rmse,
        })
        if epoch < min_epochs:
            continue
        if best_state_dict is None:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        elif val_rmse < best_val_rmse - min_delta:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= early_stopping_epochs:
            if verbose:
                print(f"Early stopping at epoch {epoch}")
            break

    if best_state_dict is None:
        raise RuntimeError("No student checkpoint was recorded.")
    model.load_state_dict(best_state_dict)
    model.eval()
    with torch.no_grad():
        target_pred = model(x_target_all.to(device), domain="T")["soh_hat"].cpu().squeeze(1).numpy()

    # True Oxford labels are used only now, after training and checkpoint selection.
    target_results = tgt_df[SAMPLE_COLUMNS].copy()
    target_results["student_pred"] = target_pred
    target_results["AE"] = np.abs(target_results["SOH"] - target_pred)
    teacher_diagnostic = tgt_df[SAMPLE_COLUMNS].copy()
    teacher_diagnostic["teacher_pred"] = teacher_mean.squeeze(1).cpu().numpy()
    teacher_diagnostic["AE"] = np.abs(teacher_diagnostic["SOH"] - teacher_diagnostic["teacher_pred"])
    student_metrics = regression_error_metrics(target_results["SOH"], target_pred)
    teacher_metrics = regression_error_metrics(teacher_diagnostic["SOH"], teacher_diagnostic["teacher_pred"])
    per_cell_rows = []
    for cell_id, frame in target_results.groupby("cell_id", sort=True):
        student_cell = regression_error_metrics(frame["SOH"], frame["student_pred"])
        teacher_cell = teacher_diagnostic.loc[frame.index]
        teacher_cell_metrics = regression_error_metrics(teacher_cell["SOH"], teacher_cell["teacher_pred"])
        per_cell_rows.append({
            "cell_id": cell_id, "n_samples": len(frame),
            **{f"student_{key}": value for key, value in student_cell.items()},
            **{f"teacher_{key}": value for key, value in teacher_cell_metrics.items()},
        })
    per_cell_df = pd.DataFrame(per_cell_rows)
    history_df = pd.DataFrame(history)
    summary = {
        "source_dataset": "NASA", "target_dataset": "Oxford",
        "adaptation_mode": "all_target_unlabeled", "evaluation_split": "all_target",
        "teacher_csv": str(teacher_csv.resolve()), "teacher_prediction": "y_pred_mean_retained",
        "model_seed": seed, "source_split_seed": source_split_seed,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3, "beta_kd": beta_kd,
        "base_loss_weight": beta_kd, "kd_loss_weight": 1.0 - beta_kd,
        "min_epochs": min_epochs, "max_epochs": max_epochs,
        "early_stopping_epochs": early_stopping_epochs, "min_delta": min_delta,
        "v_min": v_min, "v_max": v_max, "delta_v": delta_v,
        "source_train_count": len(x_train), "source_val_count": len(x_val),
        "target_count": len(tgt_df), "target_anchor_count": int(first_cycle_mask.sum().item()),
        "num_trainable_parameters": num_parameters, "epochs_trained": len(history),
        "best_epoch": best_epoch, "best_source_val_rmse": best_val_rmse,
        **{f"student_{key}": value for key, value in student_metrics.items()},
        **{f"teacher_{key}": value for key, value in teacher_metrics.items()},
    }
    if save_outputs or save_checkpoint:
        output_dir.mkdir(parents=True, exist_ok=True)
    if save_checkpoint:
        torch.save(best_state_dict, paths["checkpoint"])
    if save_outputs:
        history_df.to_csv(paths["history"], index=False)
        target_results.to_csv(paths["predictions"], index=False)
        teacher_diagnostic.to_csv(paths["teacher_diagnostic"], index=False)
        per_cell_df.to_csv(paths["per_cell_metrics"], index=False)
        pd.DataFrame([summary]).to_csv(paths["summary"], index=False)
    if verbose:
        print(f"\nBest student epoch: {best_epoch} | NASA validation RMSE: {best_val_rmse:.6f}")
        print("Post-training Oxford evaluation (all adaptation targets):")
        print(f"Student: RMSE={student_metrics['rmse']:.6f} | MAE={student_metrics['mae']:.6f}")
        print(f"Teacher: RMSE={teacher_metrics['rmse']:.6f} | MAE={teacher_metrics['mae']:.6f}")
        print("\nPer-cell metrics:")
        print(per_cell_df.to_string(index=False))
        if save_outputs or save_checkpoint:
            print("\nSaved cross student outputs to:", output_dir)
    return {
        "model": model, "output_dir": output_dir, "paths": paths,
        "history_df": history_df, "target_results": target_results,
        "teacher_diagnostic": teacher_diagnostic, "per_cell_metrics": per_cell_df,
        "summary": summary, "dataset_summary": dataset_summary,
    }


if __name__ == "__main__":
    run_cross_student(seed=46, beta_kd=0.25)
