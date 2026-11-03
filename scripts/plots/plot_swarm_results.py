"""Plot saved main or chronological swarm results without training."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.plots import plot_cell_curves, save_figure, validate_adaptation_samples
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Swarm run folder containing saved CSVs.")
    parser.add_argument("--output-dir", type=Path, help="Image destination (default: RUN_DIR/plots).")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    predictions = pd.read_csv(run_dir / "swarm_predictions.csv")
    members = pd.read_csv(run_dir / "member_summary.csv")
    batches = pd.read_csv(run_dir / "batch_selection.csv")
    metrics = pd.read_csv(run_dir / "swarm_per_cell_metrics.csv").sort_values("cell_id")
    summary = pd.read_csv(run_dir / "swarm_summary.csv").iloc[0]
    chrono = summary["adaptation_mode"] == "chronological_early_target"
    if chrono:
        validate_adaptation_samples(predictions, run_dir / "target_split.csv")
    split = "Chronological adaptation" if chrono else "Main adaptation (all Oxford inputs)"
    output = args.output_dir.resolve() if args.output_dir else run_dir / "plots"

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(members["target_rmse"], bins=min(20, len(members)), alpha=0.75, edgecolor="white")
    for suffix, label, color in (
        ("all", "All-valid ensemble", "tab:orange"),
        ("retained", "Retained ensemble", "tab:green"),
    ):
        rmse = summary[f"swarm_target_rmse_{suffix}"]
        ax.axvline(rmse, label=f"{label}: {rmse:.4f}", color=color, linestyle="--")
    ax.set(title=f"Member RMSE distribution — {split}", xlabel="Oxford adaptation RMSE", ylabel="Members")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    save_figure(fig, output / "member_rmse_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    positions = np.arange(len(metrics))
    for ax, metric in zip(axes, ("rmse", "mae")):
        ax.bar(positions - 0.18, metrics[f"{metric}_all"], width=0.36, label="All valid members", color="tab:orange")
        ax.bar(positions + 0.18, metrics[f"{metric}_retained"], width=0.36, label="Retained members", color="tab:green")
        ax.set_xticks(positions, metrics["cell_id"])
        ax.set(xlabel="Oxford cell", ylabel=metric.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"All-valid versus retained ensemble — {split}")
    save_figure(fig, output / "naive_vs_retained.png")

    cells = list(batches.groupby("cell_id", sort=True))
    ncols = min(2, len(cells))
    nrows = (len(cells) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    for ax, (cell_id, cell) in zip(axes.ravel(), cells):
        cell = cell.sort_values("batch_id")
        batch_numbers = np.arange(1, len(cell) + 1)
        ax.bar(batch_numbers, cell["N_retained"])
        ax.set(title=cell_id, xlabel="Selection batch within cell", ylabel="Retained members")
        ax.set_xticks(batch_numbers)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    fig.suptitle(f"Retained-member counts (swarm size {int(summary['N_swarm'])}) — {split}")
    save_figure(fig, output / "retained_member_counts.png")

    plot_cell_curves(
        predictions,
        {"SOH": "True SOH", "y_pred_mean_all": "All-valid mean", "y_pred_mean_retained": "Retained mean"},
        output / "soh_curves.png", f"Swarm SOH predictions — {split}",
        band=("interval95_low_retained", "interval95_high_retained"),
    )
    print(f"Saved swarm plots to: {output}")


if __name__ == "__main__":
    main()
