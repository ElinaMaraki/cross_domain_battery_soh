"""Final chronological evaluation on the reserved future Oxford samples.

This script performs NO training.

It:
1. Rebuilds the NASA -> Oxford dataset using the same preprocessing.
2. Loads the exact chronological split used by the teacher/student (70/30 by default).
3. Loads each cell's last saved retained swarm and student checkpoints (seeds 42-46).
4. Evaluates ONLY the reserved future Oxford rows.
5. Reports per-seed, mean ± std, and per-cell metrics.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cross_chrono.train_cross_student_chrono import (
    DEFAULT_TEACHER_CSV,
    load_chronological_teacher_split,
)
from src.data.cross_dataset_builder import (
    NASA_METADATA_PATH,
    OXFORD_MAT_PATH,
    build_cross_dataset,
)
from src.models.dnn import SimpleAdaptDNN
from src.models.student_dnn import TinyAdaptStudent
from src.training.swarm import SAMPLE_KEYS
from src.utils.metrics import regression_error_metrics


SEEDS = [42, 43, 44, 45, 46]
V_MIN = 3.5
V_MAX = 4.0
DELTA_V = 0.01

STUDENT_ROOT = (
    PROJECT_ROOT / "runs" / "cross_chrono" / "students"
    / "chrono_adapt0p7" / "beta_kd_0p25"
)
OUTPUT_DIR = PROJECT_ROOT / "runs" / "cross_chrono" / "students" / "final_test"


def main(
    *, student_root=None, output_dir=None, teacher_csv=None, seeds=None,
    adapt_fraction=0.70, v_min=V_MIN, v_max=V_MAX, delta_v=DELTA_V,
):
    student_root = Path(student_root) if student_root is not None else STUDENT_ROOT
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    teacher_csv = teacher_csv if teacher_csv is not None else DEFAULT_TEACHER_CSV
    seeds = seeds if seeds is not None else SEEDS
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Rebuild the dataset and recover the saved chronological split.
    data = build_cross_dataset(
        mat_path=OXFORD_MAT_PATH,
        metadata_path=NASA_METADATA_PATH,
        v_min=v_min,
        v_max=v_max,
        delta_v=delta_v,
    )
    x_target_all = data["x_target"]
    tgt_df = data["tgt_df"].copy().reset_index(drop=True)
    target_split = load_chronological_teacher_split(
        teacher_csv=teacher_csv,
        tgt_df=tgt_df,
        v_min=v_min,
        v_max=v_max,
        delta_v=delta_v,
        adapt_fraction=adapt_fraction,
    )
    adapt_idx = target_split["adapt_idx"]
    test_idx = target_split["test_idx"]

    print("\nChronological split:")
    print("Total Oxford:", len(tgt_df))
    print("Adaptation:", len(adapt_idx))
    print("Future test:", len(test_idx))
    print("\nTest split:")
    print(target_split["split_summary_df"].to_string(index=False))

    # Only reserved future samples enter the evaluation.
    x_test = x_target_all[test_idx]
    test_df = tgt_df.iloc[test_idx].copy().reset_index(drop=True)
    y_test = test_df["SOH"].to_numpy(dtype=np.float32)
    if len(x_test) != len(test_df):
        raise ValueError("Test tensor and dataframe lengths do not match.")
    print("\nFinal future test tensor:", tuple(x_test.shape))

    # Freeze each cell's last retained adaptation group for all its future rows.
    # Future predictions and SOH labels never change the saved member IDs.
    swarm_dir = Path(teacher_csv).parent
    swarm_config = target_split["teacher_summary"]
    members = pd.read_csv(swarm_dir / "member_summary.csv").set_index("member_id").sort_index()
    if members.index.tolist() != list(range(int(swarm_config["N_swarm"]))):
        raise ValueError("member_summary.csv must list every swarm member exactly once.")
    saved_groups = pd.read_csv(swarm_dir / "batch_selection.csv", dtype={"retained_member_ids": str})
    saved_groups = (
        saved_groups.sort_values(["cell_id", "local_end_idx_exclusive"])
        .groupby("cell_id", sort=True).tail(1)
    )
    if set(saved_groups["cell_id"]) != set(test_df["cell_id"]):
        raise ValueError("Every future-test cell must have a saved retained adaptation group.")
    adaptation_counts = target_split["split_summary_df"].set_index("cell_id")["adaptation_count"]
    retained_by_cell = {}
    for group in saved_groups.itertuples(index=False):
        if pd.isna(group.retained_member_ids):
            raise ValueError(f"No saved retained members for {group.cell_id}.")
        ids = [int(value) for value in group.retained_member_ids.split(",")]
        if (
            len(ids) != group.N_retained or len(set(ids)) != len(ids)
            or not set(ids).issubset(members.index)
            or group.local_end_idx_exclusive != adaptation_counts.loc[group.cell_id]
        ):
            raise ValueError(f"Invalid final retained adaptation group for {group.cell_id}.")
        retained_by_cell[group.cell_id] = ids
    member_ids = sorted({member_id for ids in retained_by_cell.values() for member_id in ids})
    checkpoints = {
        member_id: swarm_dir / "checkpoints" / f"{members.loc[member_id, 'run_name']}.pt"
        for member_id in member_ids
    }
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing swarm checkpoint:\n{checkpoint}")

    swarm_model = SimpleAdaptDNN(
        in_channels=1, input_length=x_test.shape[-1],
        conv_channels=(32, 32, 32, 32, 32, 32),
        kernel_sizes=(5, 5, 3, 3, 3, 3), strides=(1, 1, 1, 1, 1, 1),
    ).to(device)
    swarm_model.eval()
    member_predictions = {}
    with torch.no_grad():
        for index, (member_id, checkpoint) in enumerate(checkpoints.items(), start=1):
            swarm_model.load_state_dict(torch.load(checkpoint, map_location=device))
            predictions = swarm_model(x_test.to(device), domain="T")["soh_hat"]
            member_predictions[member_id] = predictions.cpu().squeeze(1).numpy()
            if index == 1 or index % 25 == 0 or index == len(checkpoints):
                print(f"Evaluated saved retained member {index}/{len(checkpoints)}")

    retained_mean = np.full(len(test_df), np.nan, dtype=np.float32)
    retained_std = np.full(len(test_df), np.nan, dtype=np.float32)
    retained_count = np.zeros(len(test_df), dtype=int)
    source_batch_ids = np.full(len(test_df), -1, dtype=int)
    retained_rows = []
    for group in saved_groups.itertuples(index=False):
        idx = np.flatnonzero(test_df["cell_id"].eq(group.cell_id).to_numpy())
        ids = retained_by_cell[group.cell_id]
        values = np.stack([member_predictions[member_id][idx] for member_id in ids])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite predictions from the saved swarm for {group.cell_id}.")
        retained_mean[idx], retained_std[idx] = values.mean(axis=0), values.std(axis=0)
        retained_count[idx], source_batch_ids[idx] = len(ids), group.batch_id
        retained_rows.append({
            "cell_id": group.cell_id, "source_batch_id": group.batch_id,
            "source_selection_mode": group.selection_mode,
            "retained_member_ids": group.retained_member_ids,
            "N_retained": len(ids), "n_test": len(idx),
        })
    swarm_predictions = test_df[SAMPLE_KEYS + ["SOH"]].copy()
    swarm_predictions["y_pred_mean_retained"] = retained_mean
    swarm_predictions["y_pred_std_retained"] = retained_std
    swarm_predictions["N_retained"] = retained_count
    swarm_predictions["source_batch_id"] = source_batch_ids
    swarm_predictions["selection_mode"] = "saved_last_adaptation_batch"
    swarm_predictions["AE_retained"] = np.abs(y_test - retained_mean)
    swarm_metrics = regression_error_metrics(y_test, retained_mean)
    swarm_summary = pd.DataFrame([{
        "n_test": len(test_df), "N_swarm": len(members), "N_loaded_retained_members": len(member_ids),
        "retention_policy": "last_saved_adaptation_batch_per_cell",
        "evaluation_split": "future_test", "teacher_csv": str(Path(teacher_csv).resolve()),
        **swarm_metrics,
    }])
    swarm_per_cell_rows = []
    for cell_id, frame in swarm_predictions.groupby("cell_id", sort=True):
        metrics = regression_error_metrics(frame["SOH"], frame["y_pred_mean_retained"])
        swarm_per_cell_rows.append({"cell_id": cell_id, "n_samples": len(frame), **metrics})
    print(
        f"\nRetained swarm future test | RMSE={swarm_metrics['rmse']:.6f} | "
        f"MAE={swarm_metrics['mae']:.6f}"
    )

    # Evaluate every requested frozen student.
    summary_rows = []
    all_prediction_frames = []
    for seed in seeds:
        checkpoint = student_root / f"seed_{seed}" / "tiny_student.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing student checkpoint:\n{checkpoint}")

        print(f"\nEvaluating seed {seed}")
        print("Checkpoint:", checkpoint)
        model = TinyAdaptStudent(
            in_channels=1,
            feature_dim=32,
            adapter_hidden_dim=16,
        ).to(device)
        state_dict = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        with torch.no_grad():
            output = model(x_test.to(device), domain="T")
            predictions = output["soh_hat"].cpu().squeeze(1).numpy()

        metrics = regression_error_metrics(y_test, predictions)
        print(
            f"Seed {seed} | "
            f"RMSE={metrics['rmse']:.6f} | "
            f"MAE={metrics['mae']:.6f}"
        )
        summary_rows.append({
            "seed": seed,
            "n_test": len(test_df),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "max_ae": metrics["max_ae"],
            "pct_ae_le_3pct": metrics["pct_ae_le_3pct"],
            "pct_ae_le_5pct": metrics["pct_ae_le_5pct"],
        })

        pred_df = test_df[["cell_id", "cycle_name", "cycle_number", "SOH"]].copy()
        pred_df["seed"] = seed
        pred_df["student_pred"] = predictions
        pred_df["AE"] = np.abs(pred_df["SOH"] - pred_df["student_pred"])
        all_prediction_frames.append(pred_df)

    # Summarize the independent student runs.
    summary_df = pd.DataFrame(summary_rows)
    print("\n========================================")
    print("FINAL CHRONOLOGICAL TEST RESULTS")
    print("========================================")
    print(summary_df.to_string(index=False))

    mean_rmse = summary_df["rmse"].mean()
    std_rmse = summary_df["rmse"].std(ddof=0)
    mean_mae = summary_df["mae"].mean()
    std_mae = summary_df["mae"].std(ddof=0)
    print("\nAcross student seeds:", ", ".join(str(seed) for seed in seeds))
    print(f"RMSE = {mean_rmse:.6f} ± {std_rmse:.6f}")
    print(f"MAE  = {mean_mae:.6f} ± {std_mae:.6f}")
    predictions_df = pd.concat(all_prediction_frames, ignore_index=True)

    # Per-cell metrics for every seed.
    per_cell_rows = []
    for seed, seed_frame in predictions_df.groupby("seed"):
        for cell_id, frame in seed_frame.groupby("cell_id", sort=True):
            metrics = regression_error_metrics(frame["SOH"], frame["student_pred"])
            per_cell_rows.append({
                "seed": seed,
                "cell_id": cell_id,
                "n_samples": len(frame),
                **metrics,
            })
    per_cell_df = pd.DataFrame(per_cell_rows)
    print("\nPer-cell future-test metrics:")
    print(per_cell_df.to_string(index=False))

    # Optional diagnostic: mean prediction across the students.
    ensemble_df = predictions_df.pivot_table(
        index=["cell_id", "cycle_name", "cycle_number", "SOH"],
        columns="seed",
        values="student_pred",
    ).reset_index()
    seed_columns = [
        col for col in ensemble_df.columns if isinstance(col, (int, np.integer))
    ]
    ensemble_df["student_mean_pred"] = ensemble_df[seed_columns].mean(axis=1)
    ensemble_df["AE"] = np.abs(ensemble_df["SOH"] - ensemble_df["student_mean_pred"])
    ensemble_metrics = regression_error_metrics(
        ensemble_df["SOH"], ensemble_df["student_mean_pred"]
    )
    print(f"\n{len(seeds)}-student mean prediction:")
    print(
        f"RMSE={ensemble_metrics['rmse']:.6f} | "
        f"MAE={ensemble_metrics['mae']:.6f}"
    )

    # Save outputs.
    swarm_predictions.to_csv(output_dir / "future_test_swarm_predictions.csv", index=False)
    swarm_summary.to_csv(output_dir / "future_test_swarm_summary.csv", index=False)
    pd.DataFrame(swarm_per_cell_rows).to_csv(output_dir / "future_test_swarm_per_cell_metrics.csv", index=False)
    pd.DataFrame(retained_rows).to_csv(output_dir / "future_test_swarm_batch_selection.csv", index=False)
    summary_df.to_csv(output_dir / "future_test_seed_summary.csv", index=False)
    predictions_df.to_csv(output_dir / "future_test_predictions.csv", index=False)
    per_cell_df.to_csv(output_dir / "future_test_per_cell_metrics.csv", index=False)
    ensemble_df.to_csv(output_dir / "future_test_student_ensemble.csv", index=False)

    overall_summary = pd.DataFrame([{
        "n_test": len(test_df),
        "n_seeds": len(seeds),
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "mean_mae": mean_mae,
        "std_mae": std_mae,
        "ensemble_rmse": ensemble_metrics["rmse"],
        "ensemble_mae": ensemble_metrics["mae"],
    }])
    overall_summary.to_csv(output_dir / "future_test_overall_summary.csv", index=False)
    print("\nSaved final chronological evaluation to:")
    print(output_dir)


if __name__ == "__main__":
    main()
