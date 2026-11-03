"""Mirror train_cross_student using the saved chronological retained swarm.

Run from the project root: python3 -m scripts.cross_chrono.train_cross_student_chrono

The teacher's target_split.csv and swarm_summary.csv determine which early
Oxford rows are used. Student training, distillation, and post-training metrics
use only those adaptation rows. Future test rows remain reserved.

The model, Adam optimizer, losses, and NASA validation rules match the original
cross student. The loss is beta_kd * base_loss + (1 - beta_kd) * kd_loss.
This script reads the saved swarm without training or changing it.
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
from src.data.splits import chronological_target_split
from src.training.swarm import SAMPLE_KEYS, sample_keys
from src.data.cross_dataset_builder import (
    NASA_METADATA_PATH,
    OXFORD_CELL_IDS,
    OXFORD_MAT_PATH,
    build_cross_dataset,
    summarize_cross_dataset,
)
from src.models.student_dnn import TinyAdaptStudent, count_trainable_parameters
from src.training.dataloaders import SourceDataset, StudentTargetDataset, split_source_train_val
from src.training.train import source_val, train_student_one_epoch
from src.utils.metrics import regression_error_metrics

DEFAULT_TEACHER_CSV = (
        PROJECT_ROOT / "runs" / "cross_chrono" / "swarm"
        /"swarm_nasa_to_oxford_chrono_adapt0p7_all_cells_N_100_v3p5_4p0_dv0p01_k1_1p0_k2_0p05_k3_0p2_split42_seed42"
        / "swarm_predictions.csv")
STUDENT_MODELS_DIR = PROJECT_ROOT / "runs" / "cross_chrono" / "students"
SAMPLE_COLUMNS = ["cell_id", "cycle_name", "cycle_number", "SOH"]


def load_chronological_teacher_split(
    teacher_csv: str | Path,
    tgt_df: pd.DataFrame,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
    adapt_fraction: float | None = None,
) -> dict:
    """Load and validate the saved swarm split, aligning by sample identity.

    The saved fraction is authoritative. An optional adapt_fraction verifies
    the expected fraction; it cannot change the split of an existing teacher.
    No true SOH labels are used to align samples or validate membership.
    """
    teacher_csv = Path(teacher_csv)
    split_path = teacher_csv.parent / "target_split.csv"
    summary_path = teacher_csv.parent / "swarm_summary.csv"
    for path in (teacher_csv, split_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Chronological swarm artifact not found:\n{path}")

    summary_df = pd.read_csv(summary_path)
    required = {
        "adapt_fraction", "adaptation_mode", "evaluation_split", "v_min", "v_max", "delta_v",
        "target_total_count", "target_adaptation_count", "target_test_count",
    }
    if len(summary_df) != 1 or not required.issubset(summary_df.columns):
        raise ValueError("swarm_summary.csv must contain one chronological swarm run with split metadata.")
    teacher_summary = summary_df.iloc[0].to_dict()
    if (
        teacher_summary["adaptation_mode"] != "chronological_early_target"
        or teacher_summary["evaluation_split"] != "adaptation"
    ):
        raise ValueError("Teacher must come from a chronological swarm evaluated on adaptation rows only.")
    saved_fraction = float(teacher_summary["adapt_fraction"])
    if not np.isfinite(saved_fraction) or not 0 < saved_fraction < 1:
        raise ValueError("The saved swarm adapt_fraction must be strictly between 0 and 1.")
    if adapt_fraction is not None and (
        not np.isfinite(adapt_fraction)
        or not 0 < adapt_fraction < 1
        or not np.isclose(adapt_fraction, saved_fraction, rtol=0, atol=1e-12)
    ):
        raise ValueError("adapt_fraction must match the saved teacher swarm; select its corresponding teacher_csv.")
    for name, value in (("v_min", v_min), ("v_max", v_max), ("delta_v", delta_v)):
        if not np.isclose(value, teacher_summary[name], rtol=0, atol=1e-9):
            raise ValueError(f"Student {name} must match the saved teacher's voltage grid.")

    manifest = pd.read_csv(split_path)
    if not set(SAMPLE_KEYS + ["split"]).issubset(manifest.columns):
        raise ValueError("target_split.csv must contain sample identities and their split membership.")
    if set(manifest["split"]) != {"adaptation", "test"}:
        raise ValueError("The saved target split must contain adaptation and test rows only.")
    full_keys = sample_keys(tgt_df, "Current Oxford target metadata")
    if sample_keys(manifest, "Saved swarm split") != full_keys:
        raise ValueError("The saved swarm split must cover exactly the current Oxford samples.")
    split_df = tgt_df[SAMPLE_KEYS].merge(
        manifest[SAMPLE_KEYS + ["split"]], on=SAMPLE_KEYS,
        how="left", validate="one_to_one", sort=False,
    )
    split_df.insert(0, "target_index", np.arange(len(tgt_df)))
    adapt_idx = np.flatnonzero(split_df["split"].eq("adaptation").to_numpy())
    test_idx = np.flatnonzero(split_df["split"].eq("test").to_numpy())
    expected_adapt, expected_test = chronological_target_split(tgt_df, saved_fraction)
    if (
        not np.array_equal(adapt_idx, np.sort(expected_adapt))
        or not np.array_equal(test_idx, np.sort(expected_test))
    ):
        raise ValueError("The saved swarm split does not match the earliest per-cell adaptation fraction.")
    for name, count in (
        ("target_total_count", len(tgt_df)),
        ("target_adaptation_count", len(adapt_idx)),
        ("target_test_count", len(test_idx)),
    ):
        if teacher_summary[name] != count:
            raise ValueError(f"Saved swarm {name} does not match its split membership.")
    teacher_df = pd.read_csv(teacher_csv)
    if not set(SAMPLE_KEYS + ["y_pred_mean_retained"]).issubset(teacher_df.columns):
        raise ValueError("Teacher CSV must contain sample identities and y_pred_mean_retained.")
    if sample_keys(teacher_df, "Teacher predictions") != sample_keys(tgt_df.iloc[adapt_idx], "Adaptation rows"):
        raise ValueError("Teacher predictions must cover exactly the adaptation rows, with no reserved test samples.")

    split_rows = []
    for cell_id, frame in split_df.groupby("cell_id", sort=True):
        adapt = frame.loc[frame["split"] == "adaptation", "cycle_number"]
        test = frame.loc[frame["split"] == "test", "cycle_number"]
        split_rows.append({
            "cell_id": cell_id, "total_count": len(frame),
            "adaptation_count": len(adapt), "test_count": len(test),
            "adaptation_first_cycle": adapt.min(), "adaptation_last_cycle": adapt.max(),
            "test_first_cycle": test.min(), "test_last_cycle": test.max(),
        })
    return {
        "adapt_fraction": saved_fraction, "adapt_idx": adapt_idx, "test_idx": test_idx,
        "split_df": split_df, "split_summary_df": pd.DataFrame(split_rows),
        "teacher_summary": teacher_summary, "teacher_split_path": split_path,
        "teacher_summary_path": summary_path,
    }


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
    adapt_fraction: float | None = None,
) -> dict:
    """Train the original tiny student on the chronological swarm's early targets.

    The saved teacher's split determines the fraction automatically. To use a
    different fraction, pass that chronological swarm's swarm_predictions.csv.
    adapt_fraction can optionally check the expected saved fraction. Only NASA
    validation selects checkpoints; reserved test rows are never forwarded.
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
    data = build_cross_dataset(
        mat_path=mat_path, metadata_path=metadata_path,
        v_min=v_min, v_max=v_max, delta_v=delta_v,
    )
    dataset_summary = summarize_cross_dataset(data)
    x_source_all, y_source_all = data["x_source"], data["y_source"]
    x_target_all = data["x_target"]
    first_cycle_mask = data["target_first_cycle_mask"]
    tgt_df = data["tgt_df"].copy().reset_index(drop=True)

    target_split = load_chronological_teacher_split(
        teacher_csv, tgt_df, v_min=v_min, v_max=v_max, delta_v=delta_v,
        adapt_fraction=adapt_fraction,
    )
    adapt_fraction = target_split["adapt_fraction"]
    adapt_idx, test_idx = target_split["adapt_idx"], target_split["test_idx"]
    x_target_adapt = x_target_all[adapt_idx]
    target_adapt_mask = first_cycle_mask[adapt_idx]
    tgt_df_adapt = tgt_df.iloc[adapt_idx].copy().reset_index(drop=True)
    anchor_counts = tgt_df_adapt.loc[target_adapt_mask.cpu().numpy()].groupby("cell_id").size()
    if (
        first_cycle_mask[test_idx].any()
        or set(anchor_counts.index) != OXFORD_CELL_IDS
        or not anchor_counts.eq(1).all()
    ):
        raise ValueError("Each Oxford cell must have exactly one fresh-cycle anchor in adaptation.")
    dataset_summary.update({
        "adapt_fraction": adapt_fraction, "target_adaptation_count": len(adapt_idx),
        "target_test_count": len(test_idx),
        "target_adaptation_counts_per_cell": tgt_df_adapt.groupby("cell_id").size().to_dict(),
        "target_test_counts_per_cell": tgt_df.iloc[test_idx].groupby("cell_id").size().to_dict(),
    })
    fraction_tag = str(adapt_fraction).replace(".", "p")
    beta_tag = str(beta_kd).replace(".", "p")
    output_dir = Path(output_dir) / f"chrono_adapt{fraction_tag}" / f"beta_kd_{beta_tag}" / f"seed_{seed}"
    paths = {
        "checkpoint": output_dir / "tiny_student.pt",
        "history": output_dir / "training_history.csv",
        "predictions": output_dir / "adaptation_predictions.csv",
        "teacher_diagnostic": output_dir / "teacher_adaptation_diagnostic.csv",
        "summary": output_dir / "student_summary.csv",
        "per_cell_metrics": output_dir / "adaptation_per_cell_metrics.csv",
        "target_split": output_dir / "target_split.csv",
        "target_split_summary": output_dir / "target_split_summary.csv",
    }

    # Reuse the NASA student's sample-key alignment and retained teacher mean.
    # StudentTargetDataset exposes curves, anchor masks and teacher predictions,
    # never the true Oxford SOH or any reserved future curves.
    teacher_mean = load_teacher_predictions(teacher_csv, tgt_df_adapt)
    if teacher_mean.shape != (len(x_target_adapt), 1) or not torch.isfinite(teacher_mean).all():
        raise ValueError("Every Oxford adaptation row must have one finite retained teacher prediction.")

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
        StudentTargetDataset(x_target_adapt, target_adapt_mask, teacher_mean),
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
        print("Oxford adaptation:", tuple(x_target_adapt.shape), "teacher:", tuple(teacher_mean.shape))
        print(f"Target adaptation: earliest {adapt_fraction:.0%} per cell, one fresh-cycle anchor per cell")
        print(target_split["split_summary_df"].to_string(index=False))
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
        # First eligible epoch is always recorded.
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
        target_pred = model(x_target_adapt.to(device), domain="T")["soh_hat"].cpu().squeeze(1).numpy()

    # True Oxford labels are used only now, after training and checkpoint selection.
    target_results = tgt_df_adapt[SAMPLE_COLUMNS].copy()
    target_results["student_pred"] = target_pred
    target_results["AE"] = np.abs(target_results["SOH"] - target_pred)
    teacher_diagnostic = tgt_df_adapt[SAMPLE_COLUMNS].copy()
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
        "adaptation_mode": "chronological_early_target", "evaluation_split": "adaptation",
        "adapt_fraction": adapt_fraction, "test_evaluated": False,
        "teacher_csv": str(teacher_csv.resolve()), "teacher_prediction": "y_pred_mean_retained",
        "teacher_split_csv": str(target_split["teacher_split_path"].resolve()),
        "teacher_summary_csv": str(target_split["teacher_summary_path"].resolve()),
        "model_seed": seed, "source_split_seed": source_split_seed,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3, "beta_kd": beta_kd,
        "base_loss_weight": beta_kd, "kd_loss_weight": 1.0 - beta_kd,
        "min_epochs": min_epochs, "max_epochs": max_epochs,
        "early_stopping_epochs": early_stopping_epochs, "min_delta": min_delta,
        "v_min": v_min, "v_max": v_max, "delta_v": delta_v,
        "source_train_count": len(x_train), "source_val_count": len(x_val),
        "target_count": len(tgt_df_adapt), "target_total_count": len(tgt_df),
        "target_adaptation_count": len(adapt_idx), "target_test_count": len(test_idx),
        "target_anchor_count": int(target_adapt_mask.sum().item()),
        "num_trainable_parameters": num_parameters, "epochs_trained": len(history),
        "best_epoch": best_epoch, "best_source_val_rmse": best_val_rmse,
        **{f"student_{key}": value for key, value in student_metrics.items()},
        **{f"teacher_{key}": value for key, value in teacher_metrics.items()},
    }
    if save_outputs or save_checkpoint:
        output_dir.mkdir(parents=True, exist_ok=True)
        target_split["split_df"].to_csv(paths["target_split"], index=False)
        target_split["split_summary_df"].to_csv(paths["target_split_summary"], index=False)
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
        print("Post-training Oxford evaluation (early adaptation rows only):")
        print(f"Student: RMSE={student_metrics['rmse']:.6f} | MAE={student_metrics['mae']:.6f}")
        print(f"Teacher: RMSE={teacher_metrics['rmse']:.6f} | MAE={teacher_metrics['mae']:.6f}")
        print("\nPer-cell metrics:")
        print(per_cell_df.to_string(index=False))
        print(f"Reserved {len(test_idx)} future Oxford rows for a later final test; test metrics deferred.")
        if save_outputs or save_checkpoint:
            print("\nSaved chronological cross student outputs to:", output_dir)
    return {
        "model": model, "output_dir": output_dir, "paths": paths,
        "history_df": history_df, "target_results": target_results,
        "teacher_diagnostic": teacher_diagnostic, "per_cell_metrics": per_cell_df,
        "summary": summary, "dataset_summary": dataset_summary,
        "adapt_fraction": adapt_fraction, "adapt_idx": adapt_idx, "test_idx": test_idx,
        "x_target_adapt": x_target_adapt, "target_adapt_mask": target_adapt_mask,
        "tgt_df_adapt": tgt_df_adapt,
        "x_target_test": x_target_all[test_idx],
        "tgt_df_test": tgt_df.iloc[test_idx].copy().reset_index(drop=True),
        "split_df": target_split["split_df"], "split_summary_df": target_split["split_summary_df"],
    }


if __name__ == "__main__":
    run_cross_student(seed=42, beta_kd=0.25)
