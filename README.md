# Battery SOH: NASA → Oxford

A self-contained presentation and reproduction project containing two experiments:

1. **`cross` — the main experiment:** labeled NASA data, all Oxford input curves available unlabeled during adaptation, a 100-member retained swarm teacher, and a compact distilled student.
2. **`cross_chrono` — the chronological experiment:** the earliest 70% of usable rows per Oxford cell for adaptation/KD, with the remaining 30% reserved for future testing.

Start with **[the presentation report](results/report.md)**. Its figures are supplied as PNG and SVG in [results/figures](results/figures). The protocols have different meanings: the main experiment reports adaptation performance; the chronological experiment reports performance on reserved future curves.

## Preserved results

| Result | RMSE | MAE | Evaluation |
|---|---:|---:|---|
| Main retained teacher, 100 members | 0.039110 | 0.031576 | All 519 Oxford adaptation inputs |
| Main selected student, beta=0.25, seed=45 | 0.028842 | 0.022776 | All 519 Oxford adaptation inputs |
| Chronological students, five seeds | 0.051192 ± 0.012617 | 0.043853 ± 0.013271 | 151 reserved future inputs |

Errors are SOH fractions. Five-seed standard deviations use `ddof=0`.

The main student is the documented deployment choice. Its checkpoint is [tiny_student.pt](artifacts/cross/students/beta_kd_0p25/seed_45/tiny_student.pt). It has 3,121 trainable parameters. All five seeds for beta=0.25 are retained, together with the five-seed beta=1.0 baseline. All five chronological students and their original future-test results are retained. Both selected swarms include all 100 member checkpoints, raw predictions, retained selections, and summaries.

## Setup

Use Python 3.12 or newer; validation used Python 3.12.10. Install dependencies from `requirements.txt` and run all commands from this project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` pins the validated package versions and records the exact validation Python version and platform in comments. The original historical training environment was not separately locked; fresh training may vary with PyTorch versions, hardware, and floating-point execution. The preserved checkpoints and predictions are the exact result artifacts.

## Reproduce the saved results

These commands do not train models:

```bash
# Verify the selected raw data, checkpoints, and saved results.
python -m scripts.reproduce verify

# Regenerate presentation tables and PNG/SVG figures.
python -m scripts.reproduce figures-and-tables

# Rebuild preprocessing and evaluate all five frozen students for each experiment.
python -m scripts.reproduce evaluate

# Evaluate either experiment separately.
python -m scripts.reproduce evaluate --experiment cross
python -m scripts.reproduce evaluate --experiment cross_chrono

# Evaluate the main no-KD baseline.
python -m scripts.reproduce evaluate --experiment cross --beta 1.0 --output-dir runs/baseline_evaluation
```

The `figures-and-tables` command generates tables and figures. The saved `results/report.md` document is maintained separately.

Fresh evaluations go to `runs/evaluation/`; preserved results in `artifacts/` are not overwritten. The chronological evaluator uses the stored membership manifest and only forwards reserved test rows. Its module is also available as `python -m scripts.cross_chrono.evaluate_cross_chrono`.

## Rerun training

The exact saved settings are in [configs/cross.json](configs/cross.json) and [configs/cross_chrono.json](configs/cross_chrono.json). Training a 100-member swarm is substantially more work than evaluating frozen students.

```bash
# Train a student using the preserved teacher (selected seed 45 by default).
python -m scripts.reproduce train --experiment cross --stage student
python -m scripts.reproduce train --experiment cross_chrono --stage student

# Train all five student seeds using the preserved teacher.
python -m scripts.reproduce train --experiment cross --stage student --all-seeds
python -m scripts.reproduce train --experiment cross_chrono --stage student --all-seeds

# Reproduce each full teacher -> student pipeline from raw data.
python -m scripts.reproduce train --experiment cross --stage pipeline --all-seeds
python -m scripts.reproduce train --experiment cross_chrono --stage pipeline --all-seeds

# Train a single domain-adaptation model or a swarm independently.
python -m scripts.reproduce train --experiment cross --stage model
python -m scripts.reproduce train --experiment cross_chrono --stage swarm
```

New models go to `runs/cross/` or `runs/cross_chrono/`. A `pipeline` run automatically supplies its newly trained swarm to its students. An independent student run uses the preserved teacher; use `--teacher-csv path/to/swarm_predictions.csv` to select a different completed swarm. Chronological students read that teacher's saved fraction and split. A new fraction requires a teacher trained on that fraction.

For a short execution check, add `--epochs 1 --no-plots`; for swarm/pipeline checks also add `--n-swarm 2`. These overrides do not reproduce the trained result. Use `--output-dir` to direct such checks to another directory.

## RA6M3 deployment test vectors

Generate the C golden test vectors for the documented main deployment student (beta=0.25, seed=45):

```bash
python -m scripts.reproduce export

# Write more vectors to a separate header.
python -m scripts.reproduce export --num-tests 20 --output runs/deployment/test_vectors.h
```

The exporter reads [the preserved checkpoint](artifacts/cross/students/beta_kd_0p25/seed_45/tiny_student.pt), rebuilds the dataset using the voltage grid in `configs/cross.json`, and evaluates evenly spaced Oxford rows on CPU with `domain="T"`. It writes [deployment/ra6m3/test_vectors.h](deployment/ra6m3/test_vectors.h) by default. The header keeps the existing `TS_NUM_TESTS`, `TS_TEST_INPUT_LEN`, `TS_TEST_INDICES`, `TS_TEST_INPUTS`, and `TS_TEST_EXPECTED` C names. Inputs are 51 preprocessed charge features; expected outputs are SOH fractions. These vectors validate inference against PyTorch; they do not train a model or export firmware/weights.

Use `--checkpoint path/to/tiny_student.pt` for another checkpoint with the same architecture and preprocessing; relative checkpoint paths resolve from the project root. Explicit output paths resolve from the working directory. The standalone exporter also works from any directory as `python /path/to/Thesis_Presentation/deployment/ra6m3/export_test_vectors.py`; it detects the project location automatically. The chronological evaluation remains a separate experiment.

## Structure

```text
configs/                  Locked settings for the two experiments
scripts/cross/            Main model, swarm, student, frozen evaluation
scripts/cross_chrono/     Separate chronological model, swarm, student, evaluation
scripts/reproduce.py      Command-line entry point
scripts/make_figures_and_tables.py  Presentation tables and figures
deployment/ra6m3/         C golden-vector exporter and generated header
src/data/                 Required NASA/Oxford preprocessing and split logic
src/models/               SimpleAdaptDNN and TinyAdaptStudent
src/training/             Losses, loaders, shared evaluation and swarm utilities
src/utils/                Metrics, uncertainty calculations, random seeds
data/                     Independent copies of the required raw inputs
artifacts/cross/          Preserved main swarm, students, and baseline
artifacts/cross_chrono/   Preserved chronological swarm, students, final test
results/                  Presentation report, tables, PNG/SVG figures
artifact_manifest.json   Preserved-file hash manifest
runs/                     New training and evaluation outputs
```

No installation or file from the original thesis project is needed. The raw-data copy contains `metadata.csv`, the Oxford MAT file, and the 2,815 NASA charge CSVs referenced by the preserved preprocessing. NASA discharge capacities are read from metadata; raw discharge and impedance time series are not required. See [data/README.md](data/README.md).

For sharing, include `data/` and `artifacts/` with the code. The large raw files and `.pt` weights are excluded from ordinary Git tracking by `.gitignore`.

## What was preserved and cleaned

The network architecture, preprocessing mathematics, objective weights, Adam optimizer, two-thirds/one-third NASA split, source-validation checkpoint rules, swarm quartile rule, and student loss are preserved. Shared helpers were extracted from historical NASA-only entry points. Training/evaluation modules have no execution side effects on import. Path fields in copied summary CSVs were made project-relative; numerical results and checkpoint bytes were preserved.

Historical sweeps, unrelated experiments, notebook drafts, IDE metadata, and caches remain in the original project. The exported project has its own copies of the data and checkpoints, with no links back to the original.

For the protocol and important interpretation details, see [docs/methodology.md](docs/methodology.md).
