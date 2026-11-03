"""Plot saved main or chronological single-model results without training."""

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.plots import plot_cell_curves, plot_history, validate_adaptation_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder containing the model's saved CSVs.")
    parser.add_argument("--run-name", help="Filename prefix, needed when the folder contains multiple model runs.")
    parser.add_argument("--output-dir", type=Path, help="Image destination (default: RUN_DIR/plots/RUN_NAME).")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    if args.run_name:
        run_name = args.run_name
    else:
        histories = sorted(run_dir.glob("*_history.csv"))
        if len(histories) != 1:
            parser.error("Expected one *_history.csv in --run-dir; use --run-name to select a run.")
        run_name = histories[0].name.removesuffix("_history.csv")

    history = pd.read_csv(run_dir / f"{run_name}_history.csv")
    adaptation_path = run_dir / f"{run_name}_adaptation_predictions.csv"
    chrono = adaptation_path.is_file()
    predictions = pd.read_csv(
        adaptation_path if chrono else run_dir / f"{run_name}_target_predictions.csv"
    )
    if chrono:
        validate_adaptation_samples(predictions, run_dir / f"{run_name}_target_split.csv")
    split = "Chronological adaptation" if chrono else "Main adaptation (all Oxford inputs)"
    output = args.output_dir.resolve() if args.output_dir else run_dir / "plots" / run_name

    plot_history(
        history, {"train_rmse": "NASA training", "val_rmse": "NASA validation"},
        output / "rmse.png", "Single model: NASA RMSE history", "RMSE",
    )
    plot_history(
        history,
        {"train_loss": "Total loss", "f1": "f1: supervised", "f2": "f2: MMD", "f3": "f3: anchor"},
        output / "losses.png", "Single model: loss history (unweighted components)", "Loss",
    )
    plot_cell_curves(
        predictions, {"SOH": "True SOH", "y_pred": "Model prediction"},
        output / "soh_curves.png", f"Single model — {split}",
    )
    predictions["AE"] = (predictions["y_pred"] - predictions["SOH"]).abs()
    plot_cell_curves(
        predictions, {"AE": "Absolute error"}, output / "absolute_error.png",
        f"Single model error — {split}", ylabel="Absolute SOH error",
    )
    print(f"Saved single-model plots to: {output}")


if __name__ == "__main__":
    main()
