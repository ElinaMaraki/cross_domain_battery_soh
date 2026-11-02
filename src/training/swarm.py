from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.metrics import regression_error_metrics
from src.utils.uncertainty import gaussian_nll, interval_coverage, uncertainty_error_correlation
PRED_LOW = 0.50
PRED_HIGH = 1.05
UNCERTAINTY_STD_FLOOR = 0.01
SAMPLE_KEYS = ["cell_id", "cycle_name", "cycle_number"]


def sample_keys(frame: pd.DataFrame, description: str) -> set[tuple]:
    keys = frame[SAMPLE_KEYS]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError(f"{description} contains missing or duplicate sample keys.")
    return set(keys.itertuples(index=False, name=None))

def select_retained_members(
    target_meta: pd.DataFrame,
    member_preds: np.ndarray,
    source_val_rmse: np.ndarray,
    batch_size: int = 20,
) -> dict:
    """Apply the NASA quartile rule and fallbacks in separate batches per cell.

    member_preds contains cleaned predictions, with invalid entries set to NaN.
    Selection uses predictions and NASA validation scores, never Oxford SOH.
    """
    target_meta = target_meta.reset_index(drop=True)
    if member_preds.ndim != 2 or member_preds.shape[1] != len(target_meta):
        raise ValueError("Member predictions must have shape [N_swarm, N_target_samples].")
    if batch_size < 1:
        raise ValueError("Selection batch_size must be positive.")
    if not np.isfinite(member_preds).any(axis=0).all():
        bad = target_meta.loc[~np.isfinite(member_preds).any(axis=0), SAMPLE_KEYS]
        raise ValueError(f"Some Oxford samples have zero valid member predictions:\n{bad}")
    source_val_rmse = np.asarray(source_val_rmse, dtype=float)
    if source_val_rmse.shape != (member_preds.shape[0],) or not np.isfinite(source_val_rmse).all():
        raise ValueError("Each swarm member must have a finite NASA validation RMSE.")

    mean_all = np.nanmean(member_preds, axis=0)
    std_all = np.nanstd(member_preds, axis=0)
    n_members, n_samples = member_preds.shape
    mean_retained = np.full(n_samples, np.nan, dtype=np.float32)
    std_retained = np.full(n_samples, np.nan, dtype=np.float32)
    retained_count = np.full(n_samples, -1, dtype=np.int32)
    selection_modes = np.full(n_samples, "", dtype=object)
    batch_rows = []

    for cell_id, frame in target_meta.groupby("cell_id", sort=True):
        cell_indices = frame.sort_values(["cycle_number", "cycle_name"]).index.to_numpy()
        for local_start in range(0, len(cell_indices), batch_size):
            idx = cell_indices[local_start:local_start + batch_size]
            batch_preds = member_preds[:, idx]
            eligible = np.flatnonzero(np.isfinite(batch_preds).all(axis=1))
            member_means = np.full(n_members, np.nan)
            member_stds = np.full(n_members, np.nan)
            q3_mean = q1_std = np.nan

            if eligible.size == 0:
                retained = np.array([], dtype=int)
                batch_mean, batch_std = mean_all[idx], std_all[idx]
                mode = "fallback_naive_no_valid_member"
            else:
                eligible_preds = batch_preds[eligible]
                means, stds = eligible_preds.mean(axis=1), eligible_preds.std(axis=1)
                member_means[eligible], member_stds[eligible] = means, stds
                q3_mean = float(np.quantile(means, 0.75))
                q1_std = float(np.quantile(stds, 0.25))
                retained = eligible[(means >= q3_mean) & (stds <= q1_std)]
                if retained.size == 0:
                    best = eligible[np.argmin(source_val_rmse[eligible])]
                    retained = np.array([best], dtype=int)
                    mode = "fallback_best_source_val_rmse"
                else:
                    mode = "quartile_rule"
                batch_mean = batch_preds[retained].mean(axis=0)
                batch_std = batch_preds[retained].std(axis=0)

            mean_retained[idx], std_retained[idx] = batch_mean, batch_std
            retained_count[idx], selection_modes[idx] = len(retained), mode
            batch_rows.append({
                "batch_id": len(batch_rows), "cell_id": cell_id,
                "global_indices": ",".join(map(str, idx)),
                "local_start_idx": local_start,
                "local_end_idx_exclusive": local_start + len(idx),
                "start_idx": int(idx[0]), "end_idx_exclusive": int(idx[-1] + 1),
                "batch_size": len(idx), "Q3_mean": q3_mean, "Q1_std": q1_std,
                "selection_mode": mode, "N_retained": len(retained),
                "retained_member_ids": ",".join(map(str, retained)),
                "batch_member_means": ",".join(f"{value:.6f}" for value in member_means),
                "batch_member_stds": ",".join(f"{value:.6f}" for value in member_stds),
                "batch_member_valid_counts": ",".join(map(str, np.isfinite(batch_preds).sum(axis=1))),
            })

    if not np.isfinite(mean_retained).all() or not np.isfinite(std_retained).all():
        raise ValueError("Some Oxford samples did not receive retained predictions.")
    return {
        "mean_all": mean_all, "std_all": std_all,
        "mean_retained": mean_retained, "std_retained": std_retained,
        "retained_count": retained_count, "selection_modes": selection_modes,
        "batch_selection_df": pd.DataFrame(batch_rows),
    }

def clean_soh_predictions(preds, low=PRED_LOW, high=PRED_HIGH):
    """Replace invalid or physically unrealistic SOH predictions with NaN."""
    preds = np.asarray(preds, dtype=np.float32)

    valid = (
        np.isfinite(preds)
        & (preds >= low)
        & (preds <= high)
    )

    return np.where(valid, preds, np.nan)

def compute_per_battery_swarm_metrics(swarm_pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute all-member and retained-swarm regression metrics per target battery."""
    rows = []

    for bid, g in swarm_pred_df.groupby("cell_id", sort=True):
        y_true = g["SOH"].to_numpy(dtype=np.float32)

        m_all = regression_error_metrics(
            y_true,
            g["y_pred_mean_all"].to_numpy(dtype=np.float32),
        )
        m_ret = regression_error_metrics(
            y_true,
            g["y_pred_mean_retained"].to_numpy(dtype=np.float32),
        )

        rows.append({
            "battery_id": bid,
            "rmse_all": m_all["rmse"],
            "mae_all": m_all["mae"],
            "max_ae_all": m_all["max_ae"],
            "pct_ae_le_3pct_all": m_all["pct_ae_le_3pct"],
            "pct_ae_le_5pct_all": m_all["pct_ae_le_5pct"],
            "rmse_retained": m_ret["rmse"],
            "mae_retained": m_ret["mae"],
            "max_ae_retained": m_ret["max_ae"],
            "pct_ae_le_3pct_retained": m_ret["pct_ae_le_3pct"],
            "pct_ae_le_5pct_retained": m_ret["pct_ae_le_5pct"],
            "mean_std_all": float(g["y_pred_effective_std_all"].mean()),
            "mean_std_retained": float(g["y_pred_effective_std_retained"].mean()),
            "mean_nll_all": float(g["gaussian_nll_all"].mean()),
            "mean_nll_retained": float(g["gaussian_nll_retained"].mean()),
            "coverage_95_all": interval_coverage(
                y_true,
                g["y_pred_mean_all"].to_numpy(dtype=np.float32),
                g["y_pred_effective_std_all"].to_numpy(dtype=np.float32),
            ),
            "coverage_95_retained": interval_coverage(
                y_true,
                g["y_pred_mean_retained"].to_numpy(dtype=np.float32),
                g["y_pred_effective_std_retained"].to_numpy(dtype=np.float32),
            ),
            "n_samples": int(len(g)),
        })

    return pd.DataFrame(rows)

def make_swarm_plot(
    target_meta: pd.DataFrame,
    member_preds: np.ndarray,
    mean_pred_all: np.ndarray,
    mean_pred_retained: np.ndarray,
    effective_std_retained: np.ndarray,
    target_battery_ids: list[str],
    out_path: str | Path,
):
    """
    Multi-target-safe plot: one subplot per target battery.

    member_preds shape: [N_SWARM, N_target_samples]
    """
    import matplotlib.pyplot as plt

    target_meta = target_meta.copy().reset_index(drop=True)
    battery_ids = sorted(target_meta["cell_id"].unique().tolist())

    n_batt = len(battery_ids)
    fig, axes = plt.subplots(
        nrows=n_batt,
        ncols=1,
        figsize=(8, max(4, 3.2 * n_batt)),
        squeeze=False,
        sharex=False,
    )
    axes = axes.ravel()

    for ax, bid in zip(axes, battery_ids):
        idx = target_meta.index[target_meta["cell_id"] == bid].to_numpy()
        g = target_meta.loc[idx].sort_values("cycle_number")
        idx = g.index.to_numpy()

        cycles = g["cycle_number"].to_numpy(dtype=np.int32)
        y_true = g["SOH"].to_numpy(dtype=np.float32)

        for i in range(member_preds.shape[0]):
            ax.plot(cycles, member_preds[i, idx], alpha=0.12, linewidth=1)

        retained_low = mean_pred_retained[idx] - 1.96 * effective_std_retained[idx]
        retained_high = mean_pred_retained[idx] + 1.96 * effective_std_retained[idx]

        ax.fill_between(
            cycles,
            retained_low,
            retained_high,
            alpha=0.15,
            label="Retained 95% interval",
        )
        ax.plot(cycles, y_true, label="True SOH", linewidth=2)
        ax.plot(cycles, mean_pred_all[idx], label="Naive swarm mean", linewidth=2)
        ax.plot(cycles, mean_pred_retained[idx], label="Retained swarm mean", linewidth=2)

        ax.set_title(f"{bid}")
        ax.set_xlabel("Cycle number")
        ax.set_ylabel("SOH")
        ax.legend(fontsize=8, ncol=2)

    target_tag = ", ".join(target_battery_ids)
    fig.suptitle(f"Swarm SOH prediction ({target_tag})", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
