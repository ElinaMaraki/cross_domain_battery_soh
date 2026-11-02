"""Mirror the cross swarm using each Oxford cell's chronological adaptation split.

Run from the project root: python3 -m scripts.cross_chrono.train_cross_swarm_chrono
Only early adaptation rows enter predictions, retained selection, and metrics.
Future test rows are reserved; their identities are saved for later testing.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from src.data.splits import chronological_target_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cross_chrono.train_cross_model_chrono import (
    run_single_cross_experiment,
)
from src.training.swarm import (
    PRED_HIGH,
    PRED_LOW,
    UNCERTAINTY_STD_FLOOR,
    clean_soh_predictions,
    compute_per_battery_swarm_metrics,
    make_swarm_plot,
)
from src.data.cross_dataset_builder import NASA_METADATA_PATH, OXFORD_CELL_IDS, OXFORD_MAT_PATH
from src.training.swarm import sample_keys, select_retained_members
from src.utils.metrics import regression_error_metrics
from src.utils.uncertainty import gaussian_nll, interval_coverage, uncertainty_error_correlation

SWARM_MODELS_DIR = PROJECT_ROOT / "runs" / "cross_chrono" / "swarm"
SAMPLE_KEYS = ["cell_id", "cycle_name", "cycle_number"]
SORT_COLUMNS = ["cell_id", "cycle_number", "cycle_name"]
TARGET_COLUMNS = SAMPLE_KEYS + ["SOH"]
DEFAULT_TRAINING_CONFIG = {
    "adapt_fraction": 0.70,
    "learning_rate": 1e-3,
    "batch_size": 20,
    "kappa1": 1.0,
    "kappa2": 0.05,
    "kappa3": 0.2,
    "min_epochs": 20,
    "max_epochs": 200,
    "rmse_threshold": 0.05,
    "early_stopping_epochs": 30,
    "min_delta": 1e-4,
    "v_min": 3.5,
    "v_max": 4.0,
    "delta_v": 0.01,
    "mat_path": OXFORD_MAT_PATH,
    "metadata_path": NASA_METADATA_PATH,
}

def run_cross_swarm(
    n_swarm: int = 30,
    base_seed: int = 42,
    source_split_seed: int = 42,
    select_batch_size: int = 20,
    output_dir: str | Path = SWARM_MODELS_DIR,
    training_config: dict | None = None,
    make_plots: bool = True,
    verbose: bool = True,
) -> dict:
    """Train chronological cross-model members using the original swarm rules.

    Model seeds vary while the NASA source split and per-cell chronological
    target split stay fixed. Set training_config['adapt_fraction'] to change
    the fraction of early Oxford rows used by every member. True Oxford SOH
    is used only for post-training adaptation metrics, never member selection.
    Reserved future rows are never predicted or evaluated by this runner.
    """
    if n_swarm < 1 or select_batch_size < 1:
        raise ValueError("n_swarm and select_batch_size must be positive.")
    overrides = training_config or {}
    unknown = set(overrides) - set(DEFAULT_TRAINING_CONFIG)
    if unknown:
        raise ValueError(f"Unknown member training settings: {sorted(unknown)}")
    config = {**DEFAULT_TRAINING_CONFIG, **overrides}
    if not np.isfinite(config["adapt_fraction"]) or not 0 < config["adapt_fraction"] < 1:
        raise ValueError("adapt_fraction must be finite and strictly between 0 and 1.")

    def tag(value) -> str:
        return str(value).replace(".", "p")

    run_prefix = (
        f"swarm_nasa_to_oxford_chrono_adapt{tag(config['adapt_fraction'])}_all_cells_N_{n_swarm}"
        f"_v{tag(config['v_min'])}_{tag(config['v_max'])}_dv{tag(config['delta_v'])}"
        f"_k1_{tag(config['kappa1'])}_k2_{tag(config['kappa2'])}_k3_{tag(config['kappa3'])}"
        f"_split{source_split_seed}_seed{base_seed}"
    )
    output_dir = Path(output_dir) / run_prefix
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: output_dir / filename
        for name, filename in {
            "member_summary": "member_summary.csv",
            "raw_predictions": "raw_member_predictions.csv",
            "batch_selection": "batch_selection.csv",
            "swarm_predictions": "swarm_predictions.csv",
            "per_cell_metrics": "swarm_per_cell_metrics.csv",
            "swarm_summary": "swarm_summary.csv",
            "target_split": "target_split.csv",
            "target_split_summary": "target_split_summary.csv",
            "plot": "swarm_curve.png",
        }.items()
    }
    member_rows, member_preds = [], []
    target_meta = reference_anchor_keys = dataset_summary = None
    split_df = split_summary_df = None

    for member_id in range(n_swarm):
        member_seed = base_seed + member_id
        if verbose:
            print(f"\nTraining chronological cross swarm member {member_id + 1}/{n_swarm} | seed={member_seed}")
        result = run_single_cross_experiment(
            seed=member_seed,
            source_split_seed=source_split_seed,
            experiment_mode="adapted",
            **config,
            evaluate_test=False,
            output_dir=checkpoint_dir,
            save_outputs=False,
            save_checkpoint=True,
            make_plots=False,
            verbose=verbose,
        )
        if result["test_eval"] is not None:
            raise ValueError("Chronological swarm members must leave final-test evaluation deferred.")
        results = result["adaptation_eval"]["target_results"].sort_values(SORT_COLUMNS).reset_index(drop=True)
        current_meta = results[TARGET_COLUMNS].copy()
        current_keys = sample_keys(current_meta, f"Member {member_id} predictions")
        target_frame = result["tgt_df_adapt"].reset_index(drop=True)
        all_target_frame = result["tgt_df"].reset_index(drop=True)
        test_frame = result["tgt_df_test"].reset_index(drop=True)
        adapt_keys = sample_keys(target_frame, f"Member {member_id} adaptation metadata")
        test_keys = sample_keys(test_frame, f"Member {member_id} reserved test metadata")
        all_keys = sample_keys(all_target_frame, f"Member {member_id} full target metadata")
        if current_keys != adapt_keys:
            raise ValueError(f"Member {member_id} predictions must cover exactly the adaptation samples.")
        if adapt_keys & test_keys or adapt_keys | test_keys != all_keys:
            raise ValueError(f"Member {member_id} adaptation and test samples must be disjoint and complete.")
        expected_adapt_idx, expected_test_idx = chronological_target_split(
            all_target_frame, adapt_fraction=config["adapt_fraction"],
        )
        if (
            adapt_keys != sample_keys(all_target_frame.iloc[expected_adapt_idx], "Expected adaptation")
            or test_keys != sample_keys(all_target_frame.iloc[expected_test_idx], "Expected reserved test")
        ):
            raise ValueError(f"Member {member_id} does not use the requested chronological target split.")
        if set(current_meta["cell_id"]) != OXFORD_CELL_IDS:
            raise ValueError("Every cross swarm member must predict all eight Oxford cells.")
        anchor_mask = np.asarray(result["target_adapt_mask"], dtype=bool).reshape(-1)
        if len(anchor_mask) != len(target_frame):
            raise ValueError(f"Member {member_id} anchor mask has the wrong length.")
        anchors = target_frame.loc[anchor_mask]
        counts = anchors.groupby("cell_id").size()
        if set(counts.index) != OXFORD_CELL_IDS or not counts.eq(1).all():
            raise ValueError("Every member must have exactly one anchor per Oxford cell.")
        anchor_keys = sample_keys(anchors, f"Member {member_id} anchors")
        current_split = result["split_df"].sort_values("target_index").reset_index(drop=True)
        current_split_summary = result["split_summary_df"].sort_values("cell_id").reset_index(drop=True)
        if (
            set(current_split["split"]) != {"adaptation", "test"}
            or sample_keys(current_split.loc[current_split["split"] == "adaptation"], "Saved adaptation split") != adapt_keys
            or sample_keys(current_split.loc[current_split["split"] == "test"], "Saved reserved test split") != test_keys
        ):
            raise ValueError(f"Member {member_id} saved split does not match its adaptation/test metadata.")
        if target_meta is None:
            target_meta = current_meta
            reference_anchor_keys = anchor_keys
            dataset_summary = result["dataset_summary"]
            split_df = current_split.copy()
            split_summary_df = current_split_summary.copy()
        elif (
            not current_meta.equals(target_meta)
            or anchor_keys != reference_anchor_keys
            or result["dataset_summary"] != dataset_summary
            or not current_split.equals(split_df)
            or not current_split_summary.equals(split_summary_df)
        ):
            raise ValueError(f"Oxford metadata, anchors, or chronological split differ for member {member_id}.")

        member_preds.append(results["y_pred"].to_numpy(dtype=np.float32))
        member_rows.append({
            "member_id": member_id, "member_seed": member_seed,
            "source_split_seed": source_split_seed, "run_name": result["run_name"],
            "best_source_val_rmse": result["best_val_rmse"], "best_epoch": result["best_epoch"],
            "evaluation_split": "adaptation", "adapt_fraction": config["adapt_fraction"],
            "target_adaptation_count": len(target_frame), "target_test_count": len(test_frame),
            "test_evaluated": False,
            **{f"target_{key}": result["adaptation_eval"][key] for key in (
                "rmse", "mae", "max_ae", "pct_ae_le_3pct", "pct_ae_le_5pct",
            )},
            "checkpoint_path": result["checkpoint_path"],
            "target_split_path": result["split_path"],
        })

    # Keep the complete membership manifest, without reserved test SOH labels.
    split_df.to_csv(paths["target_split"], index=False)
    split_summary_df.to_csv(paths["target_split_summary"], index=False)

    # Preserve raw member values before any masking or retained selection.
    member_preds_raw = np.stack(member_preds, axis=0)
    raw_naive_mean = np.mean(member_preds_raw, axis=0)
    raw_predictions_df = target_meta.copy()
    for member_id in range(n_swarm):
        raw_predictions_df[f"member_{member_id}_pred"] = member_preds_raw[member_id]
    raw_predictions_df.to_csv(paths["raw_predictions"], index=False)
    member_summary_df = pd.DataFrame(member_rows)
    member_summary_df.to_csv(paths["member_summary"], index=False)

    invalid = ~np.isfinite(member_preds_raw) | (member_preds_raw < PRED_LOW) | (member_preds_raw > PRED_HIGH)
    cleaned = clean_soh_predictions(member_preds_raw)
    selection = select_retained_members(
        target_meta, cleaned,
        member_summary_df["best_source_val_rmse"].to_numpy(dtype=float),
        batch_size=select_batch_size,
    )
    member_summary_df["invalid_pred_count"] = invalid.sum(axis=1)
    member_summary_df["invalid_pred_pct"] = 100.0 * invalid.mean(axis=1)
    for member_id, predictions in enumerate(cleaned):
        valid = predictions[np.isfinite(predictions)]
        stats = {
            "member_pred_mean_global": valid.mean() if valid.size else np.nan,
            "member_pred_std_global": valid.std() if valid.size else np.nan,
            "member_pred_min": valid.min() if valid.size else np.nan,
            "member_pred_max": valid.max() if valid.size else np.nan,
        }
        for key, value in stats.items():
            member_summary_df.loc[member_id, key] = value
    member_summary_df.to_csv(paths["member_summary"], index=False)

    swarm_pred_df = target_meta.copy()
    y_true = target_meta["SOH"].to_numpy(dtype=np.float32)
    swarm_pred_df["y_pred_mean_raw"] = raw_naive_mean
    swarm_pred_df["valid_member_count"] = np.isfinite(cleaned).sum(axis=0)
    pooled = {}

    raw_metrics = regression_error_metrics(
        y_true,
        raw_naive_mean,
    )

    for label in ("all", "retained"):
        mean, std = selection[f"mean_{label}"], selection[f"std_{label}"]
        uncertainty = gaussian_nll(y_true, mean, std, std_floor=UNCERTAINTY_STD_FLOOR)
        effective_std = uncertainty["effective_std"]
        swarm_pred_df[f"y_pred_mean_{label}"] = mean
        swarm_pred_df[f"y_pred_std_{label}"] = std
        swarm_pred_df[f"y_pred_effective_std_{label}"] = effective_std
        swarm_pred_df[f"interval95_low_{label}"] = mean - 1.96 * effective_std
        swarm_pred_df[f"interval95_high_{label}"] = mean + 1.96 * effective_std
        swarm_pred_df[f"gaussian_nll_{label}"] = uncertainty["nll_per_sample"]
        swarm_pred_df[f"AE_{label}"] = np.abs(swarm_pred_df["SOH"] - mean)
        metrics = regression_error_metrics(y_true, mean)
        metrics.update({
            "mean_std": float(effective_std.mean()), "mean_nll": uncertainty["mean_nll"],
            "uncertainty_error_corr": uncertainty_error_correlation(y_true, mean, effective_std),
            "coverage_95": interval_coverage(y_true, mean, effective_std),
        })
        pooled.update({f"swarm_target_{key}_{label}": value for key, value in metrics.items()})

    swarm_pred_df["N_retained"] = selection["retained_count"]
    swarm_pred_df["selection_mode"] = selection["selection_modes"]
    swarm_pred_df["abs_mean_shift_retained_vs_all"] = np.abs(
        selection["mean_retained"] - selection["mean_all"]
    )
    swarm_pred_df["std_reduction_all_minus_retained"] = (
        swarm_pred_df["y_pred_effective_std_all"] - swarm_pred_df["y_pred_effective_std_retained"]
    )
    batch_selection_df = selection["batch_selection_df"]
    per_cell_df = compute_per_battery_swarm_metrics(swarm_pred_df).rename(columns={"battery_id": "cell_id"})
    swarm_pred_df.to_csv(paths["swarm_predictions"], index=False)
    batch_selection_df.to_csv(paths["batch_selection"], index=False)
    per_cell_df.to_csv(paths["per_cell_metrics"], index=False)

    modes = batch_selection_df["selection_mode"].value_counts()
    summary = {
        "run_prefix": run_prefix, "source_dataset": "NASA", "target_dataset": "Oxford",
        "adaptation_mode": "chronological_early_target", "evaluation_split": "adaptation",
        "test_evaluated": False,
        "target_cell_ids": ",".join(sorted(OXFORD_CELL_IDS)), "target_cell_count": 8,
        "source_count": dataset_summary["source_count"],
        "source_battery_count": dataset_summary["source_battery_count"],
        "target_anchor_count": dataset_summary["target_anchor_count"],
        "target_total_count": dataset_summary["target_count"],
        "target_adaptation_count": dataset_summary["target_adaptation_count"],
        "target_test_count": dataset_summary["target_test_count"],
        "threshold_length": dataset_summary["threshold_length"],
        "N_swarm": n_swarm, "base_seed": base_seed, "source_split_seed": source_split_seed,
        "member_seeds": ",".join(str(base_seed + i) for i in range(n_swarm)),
        **{key: str(value) if isinstance(value, Path) else value for key, value in config.items()},
        "prediction_low": PRED_LOW, "prediction_high": PRED_HIGH,
        "uncertainty_std_floor": UNCERTAINTY_STD_FLOOR,
        "select_batch_size": select_batch_size, "num_target_samples": len(target_meta),
        "num_batches": len(batch_selection_df),
        "quartile_batches": int(modes.get("quartile_rule", 0)),
        "fallback_best_source_batches": int(modes.get("fallback_best_source_val_rmse", 0)),
        "fallback_naive_batches": int(modes.get("fallback_naive_no_valid_member", 0)),
        "fallback_batches": int((batch_selection_df["selection_mode"] != "quartile_rule").sum()),
        "mean_retained_count": float(batch_selection_df["N_retained"].mean()),
        "min_retained_count": int(batch_selection_df["N_retained"].min()),
        "max_retained_count": int(batch_selection_df["N_retained"].max()),
        "total_invalid_member_predictions_masked": int(invalid.sum()),
        "pct_invalid_member_predictions_masked": float(100.0 * invalid.mean()),
        "mean_member_target_rmse": float(member_summary_df["target_rmse"].mean()),
        "std_member_target_rmse": float(member_summary_df["target_rmse"].std(ddof=0)),
        "best_member_target_rmse": float(member_summary_df["target_rmse"].min()),
        "worst_member_target_rmse": float(member_summary_df["target_rmse"].max()),
        "mean_abs_shift_retained_vs_all": float(swarm_pred_df["abs_mean_shift_retained_vs_all"].mean()),
        "mean_std_reduction_all_minus_retained": float(swarm_pred_df["std_reduction_all_minus_retained"].mean()),
        **pooled,
        **{f"{name}_path": str(path) for name, path in paths.items()},
    }
    swarm_summary_df = pd.DataFrame([summary])
    swarm_summary_df.to_csv(paths["swarm_summary"], index=False)
    if make_plots:
        import matplotlib

        matplotlib.use("Agg")
        make_swarm_plot(
            target_meta=target_meta, member_preds=cleaned,
            mean_pred_all=selection["mean_all"], mean_pred_retained=selection["mean_retained"],
            effective_std_retained=swarm_pred_df["y_pred_effective_std_retained"].to_numpy(),
            target_battery_ids=sorted(OXFORD_CELL_IDS), out_path=paths["plot"],
        )
    if verbose:
        print(f"\nChronological cross swarm on early Oxford adaptation rows ({len(target_meta)} samples):")
        print(
            f"Individual member RMSE: {summary['mean_member_target_rmse']:.6f} "
            f"± {summary['std_member_target_rmse']:.6f}"
        )
        print(f"All valid members RMSE={pooled['swarm_target_rmse_all']:.6f} | MAE={pooled['swarm_target_mae_all']:.6f}")
        print(f"Retained members  RMSE={pooled['swarm_target_rmse_retained']:.6f} | MAE={pooled['swarm_target_mae_retained']:.6f}")
        print(
            f"Raw naive mean RMSE={raw_metrics['rmse']:.6f} | "
            f"MAE={raw_metrics['mae']:.6f}"
        )
        for label in ("all", "retained"):
            print(
                f"{label}: NLL={pooled[f'swarm_target_mean_nll_{label}']:.6f} | "
                f"95% coverage={pooled[f'swarm_target_coverage_95_{label}']:.1f}% | "
                f"uncertainty/error correlation={pooled[f'swarm_target_uncertainty_error_corr_{label}']:.3f}"
            )
        print(f"Invalid member predictions masked: {int(invalid.sum())}/{invalid.size}")
        print("\nPer-cell metrics:")
        print(per_cell_df.to_string(index=False))
        print(f"Reserved {dataset_summary['target_test_count']} future Oxford rows for final testing; test metrics deferred.")
        print("\nSaved chronological cross swarm outputs to:", output_dir)

    return {
        "output_dir": output_dir, "paths": paths,
        "member_summary_df": member_summary_df, "raw_predictions_df": raw_predictions_df,
        "swarm_pred_df": swarm_pred_df, "batch_selection_df": batch_selection_df,
        "per_cell_df": per_cell_df, "swarm_summary_df": swarm_summary_df,
        "split_df": split_df, "split_summary_df": split_summary_df,
        "dataset_summary": dataset_summary,
    }


if __name__ == "__main__":
    run_cross_swarm(n_swarm=100, base_seed=42, source_split_seed=42)
