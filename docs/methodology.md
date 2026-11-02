# Experiment protocols

## Shared pipeline

NASA is the labeled source domain; Oxford's eight cells form the target domain. The existing NASA capacity filtering, previous-charge/discharge matching, and isolated spike/dip removal are preserved. Both datasets share a 3.5–4.0 V grid with a 0.01 V step: 51 inputs per curve.

The teacher architecture is the original six-layer `SimpleAdaptDNN`: convolution channels `(32,32,32,32,32,32)`, kernels `(5,5,3,3,3,3)`, stride one, LeakyReLU activations, a target-only feature adapter, and a shared sigmoid SOH head. Source inputs bypass the target adapter.

The objective is `base_loss = 1.0*f1 + 0.05*f2 + 0.2*f3`, where `f1` is supervised NASA MSE, `f2` is Gaussian-kernel MMD, and `f3` anchors each cell's earliest usable target cycle to SOH=1. Actual Oxford SOH labels never enter training. Adam uses learning rate 0.001 and batch size 20.

The fixed source split uses seed 42. Model initialization and batch-order seeds vary across swarm members. The NASA validation RMSE selects checkpoints. The teacher's stopping rules and student's source-only early stopping are preserved. Configurations record the maximum/minimum epochs and patience.

The retained teacher has 100 members with seeds 42–141. Predictions outside `[0.50,1.05]` or non-finite values are masked. Within each cell's batches of 20 target samples, the original rule retains members with prediction mean at or above Q3 and prediction standard deviation at or below Q1. Its original source-validation fallback is preserved. Selection does not use Oxford SOH labels.

The 3,121-parameter student uses three convolution layers, adaptive global pooling, a small target adapter, and a sigmoid head. Its objective is `beta_kd*base_loss + (1-beta_kd)*kd_loss`, with MSE to the retained swarm mean for `kd_loss`. The chosen beta is 0.25: 25% base objective and 75% distillation. Beta=1.0 is the no-KD baseline, not pure distillation.

## Main experiment (`cross`)

All 519 Oxford input curves are available unlabeled to teacher adaptation and student distillation. Post-training Oxford metrics measure target adaptation on those inputs. They are transductive results, not unseen-target generalization results.

The documented presentation/deployment student is beta=0.25, seed=45. Its NASA validation score is the lowest of the five saved students with that beta. The export does not select a different checkpoint based on Oxford performance. All five runs and the beta=1.0 baseline are kept to show variability.

## Chronological experiment (`cross_chrono`)

Each cell is independently sorted by cycle number. Adaptation contains `ceil(n_cell * 0.70)` early rows. The remaining rows are future test samples: 368 adaptation / 151 test in total.

The swarm's `target_split.csv` is the authoritative membership record. Chronological students validate the manifest against the saved swarm fraction, sample identities, voltage grid, and prediction coverage. Only adaptation curves, eight fresh-cycle anchors, and aligned retained teacher predictions enter student training. Evaluation during training and checkpoint choice use NASA validation only.

The separate frozen evaluator loads all five preserved students (seeds 42–46) and forwards only reserved future inputs. The primary reported result is the mean and population standard deviation of their independent test metrics. Their mean prediction is an optional ensemble diagnostic, not the metric of a single compact student.

The future-test results already existed in the original thesis project. The clean export preserves the complete five-seed test rather than selecting the best future-test seed.

## Reproducibility and provenance

The original learned weights are preserved byte for byte. Numerical CSV results are preserved; original absolute paths in metadata fields are converted to project-relative paths. `artifact_manifest.json` records source and packaged SHA-256 hashes for each retained data/result file.

The export extracts shared helpers and removes unused experiment code without changing the retained computation. Frozen-model evaluation and short training execution checks validate the cleaned implementation. New output directories are separate from preserved artifacts.

Pinned packages describe the environment used to validate this export. The historical training environment was not separately locked. Seeds and deterministic CuDNN settings match the original; floating-point differences across systems can still affect a fresh training run. Use the archived checkpoints for exact-result review, the frozen evaluator for inference reproduction, and full training commands for a new experimental replication.
