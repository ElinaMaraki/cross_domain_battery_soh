"""Run the chronological experiment with defaults from configs/cross_chrono.json."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.paths import PROJECT_ROOT, RUNS_DIR


def main():
    config = json.loads((PROJECT_ROOT / "configs/cross_chrono.json").read_text())
    member, swarm, student = (
        config["member_training"], config["swarm"], config["student"]
    )

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    for stage, help_text in (
        ("all", "Run model, swarm, students, future-test evaluation, and plots (default)."),
        ("model", "Train the single chronological adaptation model."),
        ("swarm", "Train only the chronological swarm."),
        ("student", "Train students using an existing chronological teacher."),
        ("evaluate", "Evaluate existing students on the saved future split."),
    ):
        stages.add_argument(
            f"--{stage}", dest="stage", action="store_const", const=stage, help=help_text,
        )
    parser.set_defaults(stage="all")

    parser.add_argument("--swarm-size", dest="n_swarm", type=int, help=f"Default: {swarm['n_swarm']}.")
    parser.add_argument("--swarm-seed", dest="base_seed", type=int, help=f"Default: {swarm['base_seed']}.")
    parser.add_argument("--model-seed", type=int, help="Single-model seed; defaults to the swarm base seed.")
    parser.add_argument(
        "--student-seeds", "--student-seed", nargs="+", type=int,
        help="Default: " + " ".join(str(seed) for seed in config["replicate_seeds"]) + ".",
    )
    for name, value_type in (
        ("learning_rate", float), ("batch_size", int),
        ("kappa1", float), ("kappa2", float), ("kappa3", float),
        ("min_epochs", int), ("max_epochs", int),
        ("early_stopping_epochs", int), ("min_delta", float),
        ("rmse_threshold", float), ("beta_kd", float),
        ("source_split_seed", int), ("select_batch_size", int),
        ("adapt_fraction", float),
    ):
        default = next(
            settings[name] for settings in (member, student, swarm) if name in settings
        )
        flags = ["--" + name.replace("_", "-")]
        if name == "max_epochs":
            flags.append("--epochs")
        parser.add_argument(*flags, type=value_type, help=f"Default: {default}.")
    parser.add_argument("--teacher-csv", type=Path, help="Teacher for --student or --evaluate; defaults to the chosen chronological swarm in runs/.")
    parser.add_argument("--output-dir", type=Path, help="Experiment output root (default: runs/cross_chrono).")
    parser.add_argument("--no-plots", "-noplots", action="store_true", help="Skip the final plotting step in --all.")
    args = parser.parse_args()

    for settings in (member, student, swarm):
        for name in settings:
            value = vars(args).get(name)
            if value is not None:
                settings[name] = value
    if args.max_epochs is not None and args.min_epochs is None:
        for settings in (member, student):
            settings["min_epochs"] = min(settings["min_epochs"], settings["max_epochs"])
    seeds = args.student_seeds if args.student_seeds is not None else config["replicate_seeds"]
    if len(set(seeds)) != len(seeds):
        parser.error("student seeds must be distinct")
    if swarm["n_swarm"] < 1 or swarm["select_batch_size"] < 1:
        parser.error("swarm size and selection batch size must be positive")
    for settings in (member, student):
        if not 1 <= settings["min_epochs"] <= settings["max_epochs"]:
            parser.error("require 1 <= min-epochs <= max-epochs")
        if settings["batch_size"] < 1 or settings["early_stopping_epochs"] < 1:
            parser.error("batch size and early stopping epochs must be positive")
    if not 0 <= student["beta_kd"] <= 1 or not 0 < member["adapt_fraction"] < 1:
        parser.error("beta-kd must be between 0 and 1, and adapt-fraction strictly between 0 and 1")
    if args.teacher_csv is not None and args.stage not in {"student", "evaluate"}:
        parser.error("--teacher-csv applies to --student or --evaluate; --all uses its new swarm")

    output = args.output_dir.resolve() if args.output_dir else RUNS_DIR / "cross_chrono"
    student.pop("seed")
    fraction_tag = str(member["adapt_fraction"]).replace(".", "p")
    beta_tag = str(student["beta_kd"]).replace(".", "p")
    student_root = output / "students" / f"chrono_adapt{fraction_tag}" / f"beta_kd_{beta_tag}"
    teacher_csv = args.teacher_csv

    if args.stage in {"all", "model"}:
        from scripts.cross_chrono.train_cross_model_chrono import run_single_cross_experiment

        model_result = run_single_cross_experiment(
            seed=args.model_seed if args.model_seed is not None else swarm["base_seed"],
            source_split_seed=swarm["source_split_seed"],
            output_dir=output / "model", **member,
        )
    if args.stage in {"all", "swarm"}:
        from scripts.cross_chrono.train_cross_swarm_chrono import run_cross_swarm

        swarm_result = run_cross_swarm(
            **swarm, training_config=member, output_dir=output / "swarm",
        )
        teacher_csv = swarm_result["paths"]["swarm_predictions"]
    if args.stage in {"all", "student"}:
        from scripts.cross_chrono.train_cross_student_chrono import run_cross_student

        if teacher_csv is not None:
            student["teacher_csv"] = teacher_csv
        student_run_dirs = []
        for seed in seeds:
            result = run_cross_student(seed=seed, output_dir=output / "students", **student)
            student_root = Path(result["output_dir"]).parent
            student_run_dirs.append(result["output_dir"])
    if args.stage in {"all", "evaluate"}:
        from scripts.cross_chrono.evaluate_cross_chrono import main as evaluate_cross_chrono

        evaluate_cross_chrono(
            student_root=student_root, output_dir=output / "students/final_test",
            teacher_csv=teacher_csv, seeds=seeds, adapt_fraction=member["adapt_fraction"],
            v_min=student["v_min"], v_max=student["v_max"], delta_v=student["delta_v"],
        )

    if args.stage == "all" and not args.no_plots:
        print("\nGenerating plots for this chronological experiment...")
        plot_runs = [
            ("plot_single_model_results.py", output / "model"),
            ("plot_swarm_results.py", swarm_result["output_dir"]),
        ]
        plot_runs.extend(("plot_student_results.py", run_dir) for run_dir in student_run_dirs)
        plot_runs.append(("plot_student_results.py", output / "students/final_test"))
        for script, run_dir in plot_runs:
            command = [
                sys.executable, str(PROJECT_ROOT / "scripts/plots" / script),
                "--run-dir", str(run_dir),
            ]
            if script == "plot_single_model_results.py":
                command += ["--run-name", model_result["run_name"]]
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
