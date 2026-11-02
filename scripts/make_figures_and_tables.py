"""Build presentation tables and figures from preserved numerical results."""

import pandas as pd

from src.paths import ARTIFACTS_DIR, RESULTS_DIR


def make_figures_and_tables():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tables = RESULTS_DIR / "tables"
    figures = RESULTS_DIR / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    records = []
    for experiment in ("cross", "cross_chrono"):
        for path in sorted((ARTIFACTS_DIR / experiment / "students").rglob("student_summary.csv")):
            row = pd.read_csv(path).iloc[0]
            records.append({"experiment": experiment, "beta_kd": row["beta_kd"], "seed": int(row["model_seed"]),
                            "evaluation_split": row["evaluation_split"], "rmse": row["student_rmse"],
                            "mae": row["student_mae"], "source_val_rmse": row["best_source_val_rmse"]})
    runs = pd.DataFrame(records)
    runs.to_csv(tables / "student_adaptation_runs.csv", index=False)
    main = runs.loc[(runs["experiment"] == "cross") & (runs["beta_kd"] == 0.25)].copy()
    baseline = runs.loc[(runs["experiment"] == "cross") & (runs["beta_kd"] == 1.0)].copy()
    future_dir = ARTIFACTS_DIR / "cross_chrono/final_test"
    future = pd.read_csv(future_dir / "future_test_seed_summary.csv")
    future.to_csv(tables / "chronological_future_test_seeds.csv", index=False)
    main.to_csv(tables / "main_student_seeds.csv", index=False)
    baseline.to_csv(tables / "baseline_student_seeds.csv", index=False)
    comparison = []
    for name, rows in (("Main student, beta=0.25", main), ("No-KD baseline, beta=1.0", baseline)):
        comparison.append({"experiment": "cross", "evaluation_split": "all_target_adaptation", "configuration": name,
                           "n_seeds": len(rows), "mean_rmse": rows["rmse"].mean(), "std_rmse": rows["rmse"].std(ddof=0),
                           "mean_mae": rows["mae"].mean(), "std_mae": rows["mae"].std(ddof=0)})
    comparison.append({"experiment": "cross_chrono", "evaluation_split": "future_test", "configuration": "Chronological student, beta=0.25",
                       "n_seeds": len(future), "mean_rmse": future["rmse"].mean(), "std_rmse": future["rmse"].std(ddof=0),
                       "mean_mae": future["mae"].mean(), "std_mae": future["mae"].std(ddof=0)})
    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(tables / "five_seed_comparison.csv", index=False)

    def save(fig, name):
        fig.savefig(figures / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(figures / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    prediction = pd.read_csv(ARTIFACTS_DIR / "cross/students/beta_kd_0p25/seed_45/target_predictions.csv")
    teacher = pd.read_csv(ARTIFACTS_DIR / "cross/swarm/swarm_predictions.csv")
    keys = ["cell_id", "cycle_name", "cycle_number"]
    prediction = prediction.merge(teacher[keys + ["y_pred_mean_retained"]], on=keys, validate="one_to_one")
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), squeeze=False)
    for ax, (cell, frame) in zip(axes.ravel(), prediction.groupby("cell_id", sort=True)):
        frame = frame.sort_values("cycle_number")
        ax.plot(frame["cycle_number"], frame["SOH"], label="True SOH", color="black", linewidth=1.7)
        ax.plot(frame["cycle_number"], frame["y_pred_mean_retained"], label="Retained teacher", alpha=0.65)
        ax.plot(frame["cycle_number"], frame["student_pred"], label="Student (seed 45)", color="#1768AC")
        ax.set(title=cell, xlabel="Cycle number", ylabel="SOH")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Main experiment: all Oxford inputs available during adaptation", fontsize=14)
    fig.tight_layout()
    save(fig, "main_selected_student")

    future_predictions = pd.read_csv(future_dir / "future_test_predictions.csv")
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), squeeze=False)
    for ax, (cell, frame) in zip(axes.ravel(), future_predictions.groupby("cell_id", sort=True)):
        for _, run in frame.groupby("seed"):
            run = run.sort_values("cycle_number")
            ax.plot(run["cycle_number"], run["student_pred"], color="#E07A1F", alpha=0.35, linewidth=1)
        mean = frame.groupby("cycle_number", as_index=False).agg(SOH=("SOH", "first"), prediction=("student_pred", "mean"))
        ax.plot(mean["cycle_number"], mean["SOH"], color="black", label="True SOH", linewidth=1.7)
        ax.plot(mean["cycle_number"], mean["prediction"], color="#A84600", label="Five-student mean")
        ax.set(title=cell, xlabel="Cycle number", ylabel="SOH")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Chronological experiment: reserved future 30% only", fontsize=14)
    fig.tight_layout()
    save(fig, "chronological_future_students")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(main["seed"], main["rmse"], "o-", label="beta=0.25")
    axes[0].plot(baseline["seed"], baseline["rmse"], "s--", label="beta=1.0 (no KD)")
    axes[0].set_title("Main: all-target adaptation")
    axes[0].legend()
    axes[1].plot(future["seed"], future["rmse"], "o-", color="#A84600")
    axes[1].set_title("Chronological: reserved future test")
    for ax in axes:
        ax.set(xlabel="Student seed", ylabel="RMSE")
        ax.set_xticks(range(42, 47))
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "seed_variability")

    print("Tables:", tables)
    print("Figures:", figures)


if __name__ == "__main__":
    make_figures_and_tables()
