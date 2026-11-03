"""Small plotting helpers for saved experiment results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SAMPLE_KEYS = ["cell_id", "cycle_name", "cycle_number"]
COLORS = {
    "SOH": "tab:blue", "y_pred": "tab:orange", "AE": "tab:red",
    "student_pred": "tab:orange", "teacher_pred": "tab:green",
    "y_pred_mean_all": "tab:orange", "y_pred_mean_retained": "tab:green",
}


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def validate_adaptation_samples(predictions: pd.DataFrame, split_path: Path) -> None:
    """Ensure chronological plots cover exactly the saved adaptation samples."""
    split = pd.read_csv(split_path)
    adaptation = split.loc[split["split"].eq("adaptation"), SAMPLE_KEYS]
    membership = predictions[SAMPLE_KEYS].merge(
        adaptation, on=SAMPLE_KEYS, how="outer", indicator=True, validate="one_to_one",
    )
    if not membership["_merge"].eq("both").all():
        raise ValueError("Chronological predictions must match the saved adaptation samples.")


def plot_cell_curves(
    frame: pd.DataFrame,
    curves: dict[str, str],
    path: Path,
    title: str,
    ylabel: str = "SOH",
    band: tuple[str, str] | None = None,
) -> None:
    """Plot saved values against cycle number, with one panel per Oxford cell."""
    cells = list(frame.groupby("cell_id", sort=True))
    if not cells:
        raise ValueError("No Oxford samples to plot.")
    ncols = min(2, len(cells))
    nrows = (len(cells) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows), squeeze=False)
    for ax, (cell_id, cell) in zip(axes.ravel(), cells):
        cell = cell.sort_values(["cycle_number", "cycle_name"])
        for column, label in curves.items():
            ax.plot(
                cell["cycle_number"], cell[column], label=label,
                color=COLORS.get(column), linewidth=1.8,
                linestyle="-" if column == "SOH" else "--",
            )
        if band is not None:
            ax.fill_between(
                cell["cycle_number"], cell[band[0]], cell[band[1]],
                color="tab:green", alpha=0.15,
                label="Retained mean ± 1.96 effective SD",
            )
        ax.set(title=cell_id, xlabel="Cycle number", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    fig.suptitle(title)
    save_figure(fig, path)


def plot_history(
    history: pd.DataFrame,
    curves: dict[str, str],
    path: Path,
    title: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for column, label in curves.items():
        ax.plot(history["epoch"], history[column], label=label)
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, path)
