"""
Generate C golden test vectors from the exact NASA->Oxford preprocessing used
for the trained student.

Writes generated/test_vectors.h next to this script unless --output is supplied.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = Path("deployment/deployment_model/tiny_student_beta0p25_seed45.pt")


def fmt(v: float) -> str:
    x = float(np.float32(v))
    s = f"{x:.9g}"

    # C requires a decimal point for floating-point literals like 0f or 1f
    if "." not in s and "e" not in s.lower():
        s += ".0"

    return s + "f"


def export_test_vectors(checkpoint=None, output=None, num_tests=10, project_root=PROJECT_ROOT):
    """Load the student and write evenly spaced Oxford inputs and predictions."""
    if num_tests < 1:
        raise ValueError("num_tests must be positive")

    root = Path(project_root).resolve()
    ckpt = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINT
    if not ckpt.is_absolute():
        ckpt = root / ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(f"Student checkpoint not found: {ckpt}")

    output = Path(output) if output is not None else Path(__file__).parent / "generated" / "test_vectors.h"

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.data.cross_dataset_builder import build_cross_dataset
    from src.models.student_dnn import TinyAdaptStudent

    model = TinyAdaptStudent(
        in_channels=1,
        feature_dim=32,
        adapter_hidden_dim=16,
    )

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    data = build_cross_dataset()
    x_target = data["x_target"].float()

    n = len(x_target)
    if n == 0:
        raise RuntimeError("No Oxford target samples were produced.")
    if x_target.shape[1:] != (1, 51):
        raise RuntimeError(f"Expected target shape [N,1,51], got {tuple(x_target.shape)}")

    num_tests = min(num_tests, n)
    indices = np.linspace(0, n - 1, num_tests, dtype=int)

    with torch.no_grad():
        pred = model(x_target[indices], domain="T")["soh_hat"].squeeze(1).cpu().numpy()

    x = x_target[indices, 0, :].cpu().numpy()

    lines = [
        "#ifndef TEST_VECTORS_H",
        "#define TEST_VECTORS_H",
        "",
        f"#define TS_NUM_TESTS {num_tests}",
        "#define TS_TEST_INPUT_LEN 51",
        "",
        "static const int TS_TEST_INDICES[TS_NUM_TESTS] = {",
        "    " + ", ".join(str(int(i)) for i in indices),
        "};",
        "",
        "static const float TS_TEST_INPUTS[TS_NUM_TESTS][TS_TEST_INPUT_LEN] = {",
    ]

    for row in x:
        lines.append("    {")
        for i in range(0, 51, 6):
            vals = ", ".join(fmt(v) for v in row[i : i + 6])
            lines.append("        " + vals + ("," if i + 6 < 51 else ""))
        lines.append("    },")

    lines += [
        "};",
        "",
        "static const float TS_TEST_EXPECTED[TS_NUM_TESTS] = {",
        "    " + ", ".join(fmt(v) for v in pred),
        "};",
        "",
        "#endif /* TEST_VECTORS_H */",
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))

    print("Wrote:", output)
    print("Indices:", indices.tolist())
    print("Expected outputs:", [float(v) for v in pred])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-tests", type=int, default=10)
    args = parser.parse_args()

    if args.num_tests < 1:
        parser.error("--num-tests must be positive")

    export_test_vectors(
        checkpoint=args.checkpoint,
        output=args.output,
        num_tests=args.num_tests,
        project_root=args.project_root,
    )


if __name__ == "__main__":
    main()
