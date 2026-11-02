"""Evaluate preserved checkpoints without training or changing saved artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.cross_dataset_builder import build_cross_dataset
from src.models.student_dnn import TinyAdaptStudent
from src.paths import ARTIFACTS_DIR, RUNS_DIR
from src.utils.metrics import regression_error_metrics


def evaluate_saved_students(experiment, beta_kd=0.25, seeds=(42, 43, 44, 45, 46), output_dir=None):
    """Evaluate the main full-target experiment or the frozen future holdout.

    The main experiment's metrics describe adaptation on all Oxford inputs.
    The chronological experiment evaluates only the saved reserved test rows.
    """
    if experiment not in {"cross", "cross_chrono"}:
        raise ValueError("experiment must be cross or cross_chrono")
    data = build_cross_dataset()
    frame = data["tgt_df"].copy().reset_index(drop=True)
    target = data["x_target"]
    artifact_root = ARTIFACTS_DIR / experiment
    student_root = artifact_root / "students"
    if experiment == "cross_chrono":
        from scripts.cross_chrono.train_cross_student_chrono import load_chronological_teacher_split

        split = load_chronological_teacher_split(artifact_root / "swarm/swarm_predictions.csv", frame)
        indices = split["test_idx"]
        frame = frame.iloc[indices].copy().reset_index(drop=True)
        target = target[indices]
        fraction_tag = str(split["adapt_fraction"]).replace(".", "p")
        student_root /= f"chrono_adapt{fraction_tag}"
        evaluation_split = "future_test"
    else:
        evaluation_split = "all_target_adaptation"
    student_root /= f"beta_kd_{str(beta_kd).replace('.', 'p')}"
    device = torch.device("cpu")
    seed_rows, prediction_frames, cell_rows = [], [], []
    for seed in seeds:
        checkpoint = student_root / f"seed_{seed}" / "tiny_student.pt"
        model = TinyAdaptStudent(in_channels=1, feature_dim=32, adapter_hidden_dim=16).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            prediction = model(target.to(device), domain="T")["soh_hat"].squeeze(1).cpu().numpy()
        result = frame[["cell_id", "cycle_name", "cycle_number", "SOH"]].copy()
        result.insert(0, "seed", seed)
        result["student_pred"] = prediction
        result["AE"] = np.abs(result["SOH"] - prediction)
        prediction_frames.append(result)
        # The original chronological evaluator computes pooled errors from
        # float32 labels; keep that conversion for identical reported metrics.
        pooled_truth = result["SOH"].to_numpy(dtype=np.float32) if experiment == "cross_chrono" else result["SOH"]
        seed_rows.append({"seed": seed, "n_samples": len(frame), **regression_error_metrics(pooled_truth, prediction)})
        for cell_id, cell in result.groupby("cell_id", sort=True):
            cell_rows.append({"seed": seed, "cell_id": cell_id, "n_samples": len(cell), **regression_error_metrics(cell["SOH"], cell["student_pred"])})
    seed_summary = pd.DataFrame(seed_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    ensemble = predictions.pivot_table(
        index=["cell_id", "cycle_name", "cycle_number", "SOH"], columns="seed", values="student_pred",
    ).reset_index()
    ensemble["student_mean_pred"] = ensemble[list(seeds)].mean(axis=1)
    ensemble_metrics = regression_error_metrics(ensemble["SOH"], ensemble["student_mean_pred"])
    overall = {
        "experiment": experiment, "evaluation_split": evaluation_split,
        "beta_kd": beta_kd, "n_samples": len(frame), "n_seeds": len(seeds),
        "mean_rmse": float(seed_summary["rmse"].mean()),
        "std_rmse": float(seed_summary["rmse"].std(ddof=0)),
        "mean_mae": float(seed_summary["mae"].mean()),
        "std_mae": float(seed_summary["mae"].std(ddof=0)),
        "ensemble_rmse": ensemble_metrics["rmse"], "ensemble_mae": ensemble_metrics["mae"],
    }
    output_dir = Path(output_dir) if output_dir else RUNS_DIR / "evaluation" / experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_summary.to_csv(output_dir / "seed_summary.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(output_dir / "per_cell_metrics.csv", index=False)
    ensemble.to_csv(output_dir / "student_ensemble.csv", index=False)
    pd.DataFrame([overall]).to_csv(output_dir / "overall_summary.csv", index=False)
    return {"summary": overall, "seed_summary": seed_summary, "predictions": predictions, "output_dir": output_dir}
