"""Plot saved student training results or chronological future-test results."""

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.plots import (
    SAMPLE_KEYS, plot_cell_curves, plot_history, save_figure, validate_adaptation_samples,
)
import matplotlib.pyplot as plt


def plot_future_test_results(run_dir: Path, output: Path) -> None:
    predictions = pd.read_csv(run_dir / "future_test_predictions.csv")
    summary = pd.read_csv(run_dir / "future_test_seed_summary.csv").set_index("seed").sort_index()
    if summary.empty or not summary.index.is_unique:
        raise ValueError("Future-test summary must contain one row per student seed.")
    if set(predictions["seed"]) != set(summary.index):
        raise ValueError("Future-test predictions and summary must contain the same seeds.")
    if predictions.duplicated(["seed", *SAMPLE_KEYS]).any():
        raise ValueError("Future-test predictions contain duplicate samples for a seed.")

    seeds = list(predictions.groupby("seed", sort=True))
    reference = seeds[0][1][SAMPLE_KEYS + ["SOH"]].sort_values(SAMPLE_KEYS).reset_index(drop=True)
    for seed, frame in seeds:
        samples = frame[SAMPLE_KEYS + ["SOH"]].sort_values(SAMPLE_KEYS).reset_index(drop=True)
        if len(frame) != summary.loc[seed, "n_test"] or not samples.equals(reference):
            raise ValueError("All students must be evaluated on the same saved future samples.")

    swarm_path = run_dir / "future_test_swarm_predictions.csv"
    swarm = pd.read_csv(swarm_path) if swarm_path.is_file() else None
    if swarm is not None:
        samples = swarm[SAMPLE_KEYS + ["SOH"]].sort_values(SAMPLE_KEYS).reset_index(drop=True)
        if not samples.equals(reference):
            raise ValueError("The swarm and students must be evaluated on the same saved future samples.")
        plot_cell_curves(
            swarm, {"SOH": "True SOH", "y_pred_mean_retained": "Retained swarm"},
            output / "swarm_soh_curves.png", "Retained swarm — Chronological future test",
        )

    for seed, frame in seeds:
        seed_output = output / f"seed_{seed}"
        curves = {"SOH": "True SOH", "student_pred": "Student"}
        if swarm is not None:
            frame = frame.merge(
                swarm[SAMPLE_KEYS + ["y_pred_mean_retained"]], on=SAMPLE_KEYS, validate="one_to_one",
            )
            curves["y_pred_mean_retained"] = "Retained swarm"
        plot_cell_curves(
            frame, curves,
            seed_output / "soh_curves.png", f"Student seed {seed} — Chronological future test",
        )
        errors = frame.copy()
        errors["AE"] = (errors["student_pred"] - errors["SOH"]).abs()
        plot_cell_curves(
            errors, {"AE": "Absolute error"}, seed_output / "absolute_error.png",
            f"Student seed {seed} error — Chronological future test", ylabel="Absolute SOH error",
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    positions = range(len(summary))
    for ax, metric, color in zip(axes, ("rmse", "mae"), ("tab:blue", "tab:orange")):
        bars = ax.bar(positions, summary[metric], color=color)
        ax.set_xticks(positions, summary.index.astype(str))
        ax.set(title=metric.upper(), xlabel="Student seed", ylabel="SOH error")
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Chronological future test — {len(reference)} samples per student")
    save_figure(fig, output / "seed_metrics.png")
    print(f"Saved future-test student plots to: {output}")


def plot_student_results(run_dir: Path, output: Path) -> None:
    if (run_dir / "future_test_predictions.csv").is_file():
        plot_future_test_results(run_dir, output)
        return

    chrono = (run_dir / "adaptation_predictions.csv").is_file()
    prediction_file = "adaptation_predictions.csv" if chrono else "target_predictions.csv"
    teacher_file = "teacher_adaptation_diagnostic.csv" if chrono else "teacher_target_diagnostic.csv"
    predictions = pd.read_csv(run_dir / prediction_file)
    teacher = pd.read_csv(run_dir / teacher_file)
    history = pd.read_csv(run_dir / "training_history.csv")
    comparison = predictions.merge(
        teacher[SAMPLE_KEYS + ["teacher_pred"]], on=SAMPLE_KEYS, validate="one_to_one",
    )
    if len(comparison) != len(predictions) or len(comparison) != len(teacher):
        raise ValueError("Student and teacher CSVs must contain the same samples.")
    if chrono:
        validate_adaptation_samples(comparison, run_dir / "target_split.csv")
    split = "Chronological adaptation" if chrono else "Main adaptation (all Oxford inputs)"

    plot_history(
        history, {"source_train_rmse": "NASA training", "source_val_rmse": "NASA validation"},
        output / "rmse.png", "Student: NASA RMSE history", "RMSE",
    )
    plot_history(
        history, {"train_loss": "Total loss", "base_loss": "Base loss", "kd_loss": "KD loss"},
        output / "losses.png", "Student: loss history (unweighted components)", "Loss",
    )
    plot_cell_curves(
        predictions, {"SOH": "True SOH", "student_pred": "Student"},
        output / "soh_curves.png", f"Student {run_dir.name} — {split}",
    )
    plot_cell_curves(
        comparison, {"SOH": "True SOH", "teacher_pred": "Retained teacher", "student_pred": "Student"},
        output / "student_vs_teacher.png", f"Student and teacher {run_dir.name} — {split}",
    )
    print(f"Saved student plots to: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-dir", type=Path, help="Student seed folder or chronological final_test folder containing saved CSVs.")
    selection.add_argument("--all", action="store_true", help="Plot all saved students and future-test results under runs/cross/students and runs/cross_chrono/students.")
    parser.add_argument("--output-dir", type=Path, help="Image destination for --run-dir (default: RUN_DIR/plots).")
    args = parser.parse_args()
    if args.all and args.output_dir:
        parser.error("--output-dir is only supported with --run-dir.")
    if args.run_dir:
        run_dir = args.run_dir.resolve()
        output = args.output_dir.resolve() if args.output_dir else run_dir / "plots"
        plot_student_results(run_dir, output)
        return

    run_dirs = []
    for experiment in ("cross", "cross_chrono"):
        root = PROJECT_ROOT / "runs" / experiment / "students"
        run_dirs.extend(path.parent for path in root.rglob("training_history.csv"))
        run_dirs.extend(path.parent for path in root.rglob("future_test_predictions.csv"))
    if not run_dirs:
        parser.error("No saved student results found under runs/cross/students or runs/cross_chrono/students.")
    for run_dir in sorted(set(run_dirs)):
        plot_student_results(run_dir, run_dir / "plots")


if __name__ == "__main__":
    main()
