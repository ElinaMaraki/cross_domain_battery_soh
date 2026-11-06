"""Run the main experiment with the chosen defaults from configs/cross.json."""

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
    config = json.loads((PROJECT_ROOT / "configs/cross.json").read_text())
    member, swarm, student = (
        config["member_training"], config["swarm"], config["student"]
    )

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    for stage, help_text in (
        ("all", "Run model, swarm, student, both deployment exports, and plots (default)."),
        ("model", "Train the single adaptation model."),
        ("swarm", "Train only the swarm."),
        ("student", "Train the student using an existing teacher."),
        ("export", "Create both deployment headers from an existing checkpoint."),
    ):
        stages.add_argument(
            f"--{stage}", dest="stage", action="store_const", const=stage, help=help_text,
        )
    parser.set_defaults(stage="all")

    parser.add_argument("--swarm-size", dest="n_swarm", type=int, help=f"Default: {swarm['n_swarm']}.")
    parser.add_argument("--swarm-seed", dest="base_seed", type=int, help=f"Default: {swarm['base_seed']}.")
    parser.add_argument("--model-seed", type=int, help="Single-model seed; defaults to the swarm base seed.")
    parser.add_argument("--student-seed", type=int, help=f"Default: {student['seed']}.")
    for name, value_type in (
        ("learning_rate", float), ("batch_size", int),
        ("kappa1", float), ("kappa2", float), ("kappa3", float),
        ("min_epochs", int), ("max_epochs", int),
        ("early_stopping_epochs", int), ("min_delta", float),
        ("rmse_threshold", float), ("beta_kd", float),
        ("source_split_seed", int), ("select_batch_size", int),
    ):
        default = next(
            settings[name] for settings in (member, student, swarm) if name in settings
        )
        flags = ["--" + name.replace("_", "-")]
        if name == "max_epochs":
            flags.append("--epochs")
        parser.add_argument(*flags, type=value_type, help=f"Default: {default}.")
    parser.add_argument("--teacher-csv", type=Path, help="Teacher predictions for --student; defaults to the chosen swarm in runs/.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for --export; defaults to the selected student in runs/.")
    parser.add_argument("--output-dir", type=Path, help="Experiment output root (default: runs/cross).")
    parser.add_argument("--export-dir", type=Path, help="Header destination (default: deployment/ra6m3/generated, or OUTPUT_DIR/generated).")
    parser.add_argument("--num-tests", type=int, default=10)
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
    if swarm["n_swarm"] < 1 or swarm["select_batch_size"] < 1:
        parser.error("swarm size and selection batch size must be positive")
    for settings in (member, student):
        if not 1 <= settings["min_epochs"] <= settings["max_epochs"]:
            parser.error("require 1 <= min-epochs <= max-epochs")
        if settings["batch_size"] < 1 or settings["early_stopping_epochs"] < 1:
            parser.error("batch size and early stopping epochs must be positive")
    if not 0 <= student["beta_kd"] <= 1 or args.num_tests < 1:
        parser.error("beta-kd must be between 0 and 1, and num-tests must be positive")
    if args.checkpoint is not None and args.stage != "export":
        parser.error("--checkpoint applies to --export; --all exports its newly trained student")
    if args.teacher_csv is not None and args.stage != "student":
        parser.error("--teacher-csv applies to --student; --all uses its newly trained swarm")

    output = args.output_dir.resolve() if args.output_dir else RUNS_DIR / "cross"
    student_seed = args.student_seed if args.student_seed is not None else student["seed"]
    student.pop("seed")
    beta_tag = str(student["beta_kd"]).replace(".", "p")
    checkpoint = args.checkpoint or (
        output / "students" / f"beta_kd_{beta_tag}"
        / f"seed_{student_seed}" / "tiny_student.pt"
    )
    teacher_csv = args.teacher_csv

    if args.stage in {"all", "model"}:
        from scripts.cross.train_cross_model import run_single_cross_experiment

        model_result = run_single_cross_experiment(
            seed=args.model_seed if args.model_seed is not None else swarm["base_seed"],
            source_split_seed=swarm["source_split_seed"],
            output_dir=output / "model", **member,
        )
    if args.stage in {"all", "swarm"}:
        from scripts.cross.train_cross_swarm import run_cross_swarm

        swarm_result = run_cross_swarm(
            **swarm, training_config=member, output_dir=output / "swarm",
        )
        teacher_csv = swarm_result["paths"]["swarm_predictions"]
    if args.stage in {"all", "student"}:
        from scripts.cross.train_cross_student import run_cross_student

        if teacher_csv is not None:
            student["teacher_csv"] = teacher_csv
        student_result = run_cross_student(
            seed=student_seed, output_dir=output / "students", **student,
        )
        checkpoint = student_result["paths"]["checkpoint"]
    if args.stage in {"all", "export"}:
        export_dir = args.export_dir or (
            output / "generated" if args.output_dir else PROJECT_ROOT / "deployment/ra6m3/generated"
        )
        for script, header in (
            ("export_model_weights.py", "model_weights.h"),
            ("export_test_vectors.py", "test_vectors.h"),
        ):
            command = [
                sys.executable, str(PROJECT_ROOT / "deployment/ra6m3" / script),
                "--checkpoint", str(checkpoint),
                "--output", str(export_dir.resolve() / header),
            ]
            if script == "export_test_vectors.py":
                command += ["--num-tests", str(args.num_tests)]
            subprocess.run(command, check=True)

    if args.stage == "all" and not args.no_plots:
        print("\nGenerating plots for this main experiment...")
        for script, run_dir in (
            ("plot_single_model_results.py", output / "model"),
            ("plot_swarm_results.py", swarm_result["output_dir"]),
            ("plot_student_results.py", student_result["output_dir"]),
        ):
            command = [
                sys.executable, str(PROJECT_ROOT / "scripts/plots" / script),
                "--run-dir", str(run_dir),
            ]
            if script == "plot_single_model_results.py":
                command += ["--run-name", model_result["run_name"]]
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
