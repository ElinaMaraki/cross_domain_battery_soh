# Battery SOH: NASA → Oxford

Code for reproducing the selected battery SOH experiments and exporting the final student model to a Renesas RA6M3 microcontroller.

1. **`cross` — the main experiment:** labeled NASA data, all Oxford input curves available unlabeled during adaptation, a 100-member retained swarm teacher, and a compact distilled student.
2. **`cross_chrono` — the chronological experiment:** the earliest 70% of usable rows per Oxford cell for adaptation and distillation, with the remaining 30% reserved for future testing.

## Final results

| Result | RMSE | MAE | Evaluation |
|---|---:|---:|---|
| Main retained teacher, 100 members | 0.039110 | 0.031576 | All 519 Oxford adaptation inputs |
| Main selected student, beta=0.25, seed=45 | 0.028842 | 0.022776 | All 519 Oxford adaptation inputs |
| Chronological students, five seeds | 0.058418 ± 0.008806 | 0.051313 ± 0.009585 | 151 reserved future inputs |

Errors are SOH fractions. The five-seed standard deviations use `ddof=0`.

Final checkpoints, predictions, training histories, and split files are kept in `runs/`. The chosen main student is [beta=0.25, seed=45](runs/cross/students/beta_kd_0p25/seed_45/tiny_student.pt), with 3,121 trainable parameters. Chronological evaluation includes all five seeds, 42–46. Historical sweeps, baseline comparisons, and presentation work remain in the previous project.

## Setup and data

Use Python 3.12 or newer; validation used Python 3.12.10. Run commands from the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The required inputs are `data/metadata.csv`, the NASA charge CSVs in `data/raw/`, and `data/Oxford_Battery_Degradation_Dataset_1.mat`. See [data/README.md](data/README.md) for details. The code uses these local files without accessing the previous project.

`requirements.txt` pins the validated package versions and records the validation Python version and platform. Fresh training results can vary across software versions and hardware.

## Train the experiments

The chosen defaults are in [configs/cross.json](configs/cross.json) and [configs/cross_chrono.json](configs/cross_chrono.json): 100 swarm members, `kappa2=0.05`, `beta_kd=0.25`, main student seed 45, and chronological student seeds 42–46.

```bash
# Main experiment: single model, swarm, chosen student, deployment headers, and plots.
python scripts/reproduce_main.py --all

# Chronological experiment: single model, swarm, five students, future testing, and plots.
python scripts/reproduce_chrono.py --all
```

Each full workflow passes its newly trained swarm predictions to its students. The main workflow exports that student's checkpoint; the chronological workflow evaluates its students using that teacher's saved split. Both `--all` workflows then call the separate plotting scripts for the model, swarm, and students from that run. The chronological workflow also plots its future-test results. Images are saved in each run's `plots/` subfolder, with single-model plots grouped under the run's filename prefix.

Add `--no-plots` (also accepted as `-noplots`) to skip the final plotting step while running the complete pipeline:

```bash
python scripts/reproduce_main.py --all --no-plots
python scripts/reproduce_chrono.py --all --no-plots
```

Run individual stages when the other files already exist:

```bash
python scripts/reproduce_main.py --model
python scripts/reproduce_main.py --swarm
python scripts/reproduce_main.py --student
python scripts/reproduce_main.py --export

# Chronological training also supports --model, --swarm, and --student.
python scripts/reproduce_chrono.py --evaluate
```

Independent student stages use the chosen existing swarm in `runs/`. To use another swarm, pass `--teacher-csv path/to/swarm_predictions.csv`; chronological evaluation accepts this option too. After a separate swarm run with different settings or an output directory, supply its teacher CSV explicitly.

Command-line arguments override the JSON defaults without editing the files. Omitting a stage flag runs `--all`:

```bash
python scripts/reproduce_main.py \
    --swarm-size 50 \
    --kappa2 0.1 \
    --student-seed 43 \
    --output-dir runs/main_swarm50_kappa0p1_seed43
```

Shared options such as `--kappa2`, `--learning-rate`, and `--epochs` apply to teacher and student training. Chronological runs accept `--student-seeds 42 43 44 45 46` and `--adapt-fraction 0.7`. Use either script's `--help` to see all options.

Outputs default to `runs/cross/` and `runs/cross_chrono/`. Use `--output-dir` to keep new experiments separate from the final runs. With a main output directory, deployment headers go into its `generated/` subfolder; otherwise they go to `deployment/ra6m3/generated/`. `--export-dir` overrides the header destination.

Training scripts save checkpoints and CSV results without generating plots. A short execution check can use `--swarm-size 1 --epochs 1` and a separate output directory. These settings do not reproduce the final results.

## Plot saved results

These commands read saved CSVs without loading datasets or retraining models:

```bash
python scripts/plots/plot_single_model_results.py --run-dir runs/cross/model
python scripts/plots/plot_swarm_results.py --run-dir runs/cross/swarm/swarm_nasa_to_oxford_all_cells_N_100_v3p5_4p0_dv0p01_k1_1p0_k2_0p05_k3_0p2_split42_seed42
python scripts/plots/plot_student_results.py --run-dir runs/cross/students/beta_kd_0p25/seed_45

# The same student script handles chronological adaptation results.
python scripts/plots/plot_student_results.py --run-dir runs/cross_chrono/students/chrono_adapt0p7/beta_kd_0p25/seed_42

# Plot the saved chronological future-test evaluation separately.
python scripts/plots/plot_student_results.py --run-dir runs/cross_chrono/students/final_test

# Plot every saved cross student, chronological student, and future-test result.
python scripts/plots/plot_student_results.py --all
```

Each script writes PNG images into the supplied run folder's `plots/` subfolder. Model figures are grouped under the run's filename prefix. Use `--output-dir` to select another destination. If a model folder contains multiple runs, select the filename prefix with `--run-name`.

The student script's `--all` option finds saved results under `runs/cross/students/` and `runs/cross_chrono/students/` and writes each run's plots to its own `plots/` subfolder. Use `--run-dir` for an individual run or a custom `--output-dir`. Plotting reads the existing evaluation CSVs; rerun chronological evaluation after retraining to refresh future-test results.

Single-model plots include NASA RMSE, losses, per-cell SOH, and absolute errors. Swarm plots include member RMSE distribution, all-valid versus retained RMSE/MAE, retained counts by batch, and SOH curves with the saved retained uncertainty band. Student plots include NASA RMSE, losses, SOH curves, and student/teacher comparisons.

Chronological training plots use only the saved adaptation samples. Passing the `final_test` folder to the student plotting script instead reads `future_test_predictions.csv` and `future_test_seed_summary.csv`. It saves per-cell SOH and absolute-error curves under `final_test/plots/seed_<seed>/`, plus `final_test/plots/seed_metrics.png` comparing RMSE and MAE across all evaluated seeds. This step creates no training histories and selects no winning seed.

When `future_test_swarm_predictions.csv` is present, future-test plots also include the retained swarm alongside each student and save a separate `final_test/plots/swarm_soh_curves.png`.

Loss components are shown unweighted alongside the total weighted loss. Swarm comparisons use the all-valid-member mean; the unfiltered raw mean is a separate saved quantity. The uncertainty band is the retained mean ± 1.96 effective standard deviations, without a claim of calibrated coverage.

## Evaluate chronological generalization

Evaluate the five chronological students on the reserved future Oxford samples:

```bash
python scripts/reproduce_chrono.py --evaluate
```

The evaluator loads the checkpoints from `runs/cross_chrono/students/chrono_adapt0p7/beta_kd_0p25/`, recovers the current swarm's saved chronological split, and evaluates only the 151 future samples. For swarm evaluation, it reads `batch_selection.csv` and freezes each cell's last saved retained adaptation group for all future samples of that cell. It loads only the member checkpoints needed by those groups. Membership and equal averaging weights stay fixed: future predictions and SOH labels do not select, remove, or replace members. True future SOH is used only to score predictions afterward. It performs no training or best-seed selection.

Results are saved to [runs/cross_chrono/students/final_test](runs/cross_chrono/students/final_test), including per-seed metrics, per-cell metrics, predictions, mean ± standard deviation, and an optional five-student ensemble diagnostic.

The retained swarm adds `future_test_swarm_predictions.csv`, `future_test_swarm_summary.csv`, `future_test_swarm_per_cell_metrics.csv`, and `future_test_swarm_batch_selection.csv` in the same folder. These contain future predictions, overall and per-cell errors, and each cell's fixed retained member IDs with their source adaptation batch ID. Keep those retained member checkpoints to run this evaluation.

The main experiment's Oxford metrics are saved during training. Since all Oxford inputs are used during adaptation, those metrics describe adaptation performance.

## RA6M3 deployment

Generate both headers from the chosen main student in `runs/`:

```bash
python scripts/reproduce_main.py --export
```

Use `--checkpoint path/to/tiny_student.pt` to export another checkpoint. The standalone exporters remain available and default to the copied checkpoint in `deployment/deployment_model/`:

```bash
python deployment/ra6m3/export_model_weights.py
python deployment/ra6m3/export_test_vectors.py
```

Both headers are written to `deployment/ra6m3/generated/` by default.

See [deployment/README.md](deployment/README.md) for file descriptions and the four files to copy into the Renesas e² studio project.

### Embedded deployment results

The selected distilled student (`beta_kd=0.25`, seed 45) was deployed on a Renesas RA6M3 microcontroller to measure its memory footprint and inference performance for battery-management applications.

| Model footprint | Measured result |
|---|---:|
| Trainable parameters | 3,121 |
| Model weights (FP32) | ~12.2 KiB |
| Application Flash usage | ~19.7 KiB |
| SRAM usage | ~6.25 KiB |
| Heap usage | 0 B |
| Peak stack usage | ~136 B |

| Inference performance | Result |
|---|---|
| MCU | Renesas RA6M3 |
| Input size | 51-point normalized partial charging feature vector |
| Average inference latency | ~3.304 ms |
| Output | Single SOH estimate |
| Output range | [0, 1] |

The input features correspond to the 3.5–4.0 V charging interval. Only the compact student is needed for deployment; the original 100-member swarm is used during training.

### Numerical verification

Ten representative Oxford input vectors were evaluated with both PyTorch and the RA6M3 implementation. The reported maximum difference was effectively zero at the recorded precision. The PyTorch reference outputs below are rounded to six decimal places and match the golden vectors in [test_vectors.h](deployment/ra6m3/generated/test_vectors.h).

| Test | Reference SOH output |
|---:|---:|
| 1 | 0.957583 |
| 2 | 0.828741 |
| 3 | 0.845538 |
| 4 | 0.893153 |
| 5 | 0.945897 |
| 6 | 0.913880 |
| 7 | 0.867005 |
| 8 | 0.864610 |
| 9 | 0.908946 |
| 10 | 0.824659 |

The deployed student produces an SOH estimate in approximately 3.3 ms using the following inference flow:

```text
Partial charging curve → 51-point normalized feature vector → Tiny student → SOH estimate
```

The current embedded validation covers neural-network inference using preprocessed charging vectors. Raw voltage/current preprocessing is performed outside the microcontroller and is excluded from the reported inference latency.

## Structure

```text
configs/                 Settings for the two experiments
scripts/cross/           Main model, swarm, and student training
scripts/cross_chrono/    Chronological training and future-test evaluation
scripts/plots/          Plot saved model, swarm, and student results
scripts/reproduce_main.py    Main experiment and deployment commands
scripts/reproduce_chrono.py  Chronological experiment and evaluation commands
deployment/              Deployment checkpoint, exporters, and C inference
src/data/                NASA/Oxford preprocessing and split logic
src/models/              SimpleAdaptDNN and TinyAdaptStudent
src/training/            Losses, loaders, evaluation, and swarm utilities
src/utils/               Metrics, uncertainty calculations, and random seeds
data/                    Required local input data
runs/                    Final runs and new experiment outputs
docs/methodology.md       Experiment protocols
```

The default `.gitignore` includes run CSVs, plots, student checkpoints, and standalone model checkpoints. It excludes the large raw inputs and most swarm member checkpoints, while keeping the 18 saved retained-member checkpoints needed by the current chronological future-test evaluation. The checkpoint exceptions match member seeds listed in `member_summary.csv`; update them if a new swarm run changes the retained groups. The saved teacher CSVs support student training without loading swarm checkpoints. Repeating inference with the full original swarm requires its other checkpoints separately.

See [docs/methodology.md](docs/methodology.md) for the training and evaluation protocols.
