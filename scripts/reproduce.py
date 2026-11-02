"""Commands for checking artifacts, building figures and tables, evaluating, training, and deployment export."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from src.paths import PROJECT_ROOT, RUNS_DIR


def verify_artifacts():
    manifest = json.loads((PROJECT_ROOT / "artifact_manifest.json").read_text())
    failures = []
    for record in manifest["files"]:
        path = PROJECT_ROOT / record["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            failures.append(record["path"])
    if failures:
        raise RuntimeError("Missing or changed preserved files:\n" + "\n".join(failures))
    print(f"Verified {len(manifest['files'])} preserved data and result files.")


def train(args):
    config = json.loads((PROJECT_ROOT / "configs" / f"{args.experiment}.json").read_text())
    package = "scripts." + args.experiment
    suffix = "_chrono" if args.experiment == "cross_chrono" else ""
    member = dict(config["member_training"])
    student = dict(config["student"])
    swarm = dict(config["swarm"])
    if args.epochs:
        if args.epochs < 1:
            raise ValueError("epochs must be positive")
        for settings in (member, student):
            settings["max_epochs"] = args.epochs
            settings["min_epochs"] = min(settings["min_epochs"], args.epochs)
    output = Path(args.output_dir) if args.output_dir else RUNS_DIR / args.experiment
    teacher_csv = Path(args.teacher_csv) if args.teacher_csv else None
    if args.stage == "model":
        runner = importlib.import_module(f"{package}.train_cross_model{suffix}").run_single_cross_experiment
        result = runner(seed=args.seed if args.seed is not None else swarm["base_seed"], source_split_seed=swarm["source_split_seed"], output_dir=output / "model", make_plots=not args.no_plots, **member)
        print("Checkpoint:", result["checkpoint_path"])
    elif args.stage in {"swarm", "pipeline"}:
        runner = importlib.import_module(f"{package}.train_cross_swarm{suffix}").run_cross_swarm
        if args.n_swarm is not None:
            swarm["n_swarm"] = args.n_swarm
        if args.seed is not None:
            swarm["base_seed"] = args.seed
        result = runner(**swarm, training_config=member, output_dir=output / "swarm", make_plots=not args.no_plots)
        teacher_csv = result["paths"]["swarm_predictions"]
        print("Teacher CSV:", teacher_csv)
    if args.stage in {"student", "pipeline"}:
        runner = importlib.import_module(f"{package}.train_cross_student{suffix}").run_cross_student
        seeds = config["replicate_seeds"] if args.all_seeds else [args.seed if args.seed is not None else student.pop("seed")]
        student.pop("seed", None)
        if teacher_csv is not None:
            student["teacher_csv"] = teacher_csv
        for seed in seeds:
            runner(seed=seed, output_dir=output / "students", **student)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check all preserved data and artifact hashes.")
    commands.add_parser("figures-and-tables", help="Regenerate presentation CSV tables and PNG/SVG figures from saved results.")
    evaluate = commands.add_parser("evaluate", help="Evaluate frozen students without training.")
    evaluate.add_argument("--experiment", choices=("cross", "cross_chrono", "both"), default="both")
    evaluate.add_argument("--beta", type=float, default=0.25)
    evaluate.add_argument("--output-dir", type=Path)
    export = commands.add_parser("export", help="Generate RA6M3 C golden test vectors for the selected main student.")
    export.add_argument("--checkpoint", type=Path, help="Student weights; relative paths use the project root (default: preserved beta=0.25, seed=45).")
    export.add_argument("--output", type=Path, help="Header destination (default: deployment/ra6m3/test_vectors.h).")
    export.add_argument("--num-tests", type=int, default=10, help="Positive number of evenly spaced Oxford inputs to export.")
    training = commands.add_parser("train", help="Rerun the configured model, swarm, or student.")
    training.add_argument("--experiment", choices=("cross", "cross_chrono"), required=True)
    training.add_argument("--stage", choices=("model", "swarm", "student", "pipeline"), required=True)
    training.add_argument("--seed", type=int)
    training.add_argument("--all-seeds", action="store_true", help="Train student seeds 42 through 46.")
    training.add_argument("--teacher-csv", type=Path, help="Use a newly trained teacher instead of the preserved teacher.")
    training.add_argument("--n-swarm", type=int)
    training.add_argument("--epochs", type=int, help="Override both maximum epochs and the minimum if needed.")
    training.add_argument("--output-dir", type=Path)
    training.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        verify_artifacts()
    elif args.command == "figures-and-tables":
        from scripts.make_figures_and_tables import make_figures_and_tables
        make_figures_and_tables()
    elif args.command == "evaluate":
        from src.training.frozen import evaluate_saved_students
        experiments = ("cross", "cross_chrono") if args.experiment == "both" else (args.experiment,)
        for experiment in experiments:
            output = args.output_dir / experiment if args.output_dir else None
            result = evaluate_saved_students(experiment, beta_kd=args.beta, output_dir=output)
            print(result["seed_summary"].to_string(index=False))
            print(result["summary"])
            print("Saved evaluation to:", result["output_dir"])
    elif args.command == "export":
        if args.num_tests < 1:
            parser.error("--num-tests must be positive")
        from deployment.ra6m3.export_test_vectors import export_test_vectors
        export_test_vectors(checkpoint=args.checkpoint, output=args.output, num_tests=args.num_tests)
    else:
        if args.all_seeds and args.stage not in {"student", "pipeline"}:
            parser.error("--all-seeds applies to student or pipeline stages")
        train(args)


if __name__ == "__main__":
    main()
