from pathlib import Path
import pandas as pd

def make_experiment_plots(
    history_df: pd.DataFrame,
    target_results: pd.DataFrame,
    rmse_plot_path: Path,
    loss_plot_path: Path,
    target_plot_path: Path,
    save_outputs: bool = True,
    show_plots: bool = False,
) -> None:
    """Plot each Oxford cell separately, plus NASA training and loss histories."""
    if not show_plots:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = list(target_results.groupby("cell_id", sort=True))
    ncols = min(2, len(cells))
    nrows = (len(cells) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3 * nrows), squeeze=False)
    for ax, (cell_id, frame) in zip(axes.ravel(), cells):
        frame = frame.sort_values(["cycle_number", "cycle_name"])
        ax.plot(frame["cycle_number"], frame["SOH"], label="True SOH", linewidth=2)
        ax.plot(
            frame["cycle_number"], frame["y_pred"],
            label="Predicted SOH", linewidth=2, linestyle="--",
        )
        ax.set(title=cell_id, xlabel="Cycle number", ylabel="SOH")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    fig.suptitle("NASA to Oxford: target SOH predictions")
    fig.tight_layout()
    if save_outputs:
        fig.savefig(target_plot_path, dpi=200)
    if show_plots:
        plt.show(block=False)
    else:
        plt.close(fig)

    for columns, ylabel, title, path in (
        (("train_rmse", "val_rmse"), "RMSE", "NASA source training history", rmse_plot_path),
        (("f1", "f2", "f3"), "Loss term", "NASA to Oxford: loss components", loss_plot_path),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        for column in columns:
            ax.plot(history_df["epoch"], history_df[column], label=column)
        ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
        ax.legend()
        fig.tight_layout()
        if save_outputs:
            fig.savefig(path, dpi=200)
        if show_plots:
            plt.show(block=False)
        else:
            plt.close(fig)
    if show_plots:
        plt.show()
