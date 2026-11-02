"""Evaluate all five preserved main students on the Oxford adaptation inputs."""

from src.training.frozen import evaluate_saved_students


def main():
    result = evaluate_saved_students("cross")
    print(result["seed_summary"].to_string(index=False))
    print(result["summary"])
    print("Saved evaluation to:", result["output_dir"])


if __name__ == "__main__":
    main()
