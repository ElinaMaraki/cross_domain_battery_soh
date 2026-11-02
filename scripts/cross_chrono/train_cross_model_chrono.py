"""Train NASA -> Oxford using only each cell's earliest 70% for adaptation.

Run from the project root:
    python3 -m scripts.cross_chrono.train_cross_model_chrono

The remaining 30% is reserved for a later final test. Test predictions and
metrics are produced only when evaluate_test=True (Python argument: evaluate_test=True).
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.evaluation import evaluate_target_source_path
from src.training.plots import make_experiment_plots
from src.training.evaluation import evaluate_target
from src.utils.reproducibility import set_seed
from src.data.cross_dataset_builder import (
    NASA_METADATA_PATH,
    OXFORD_MAT_PATH,
    build_cross_dataset,
    summarize_cross_dataset,
)
from src.models.dnn import SimpleAdaptDNN
from src.data.splits import chronological_target_split
from src.training.dataloaders import SourceDataset, TargetDataset, split_source_train_val
from src.training.train import source_val, train_one_epoch

MODELS_DIR = PROJECT_ROOT / "runs" / "cross_chrono" / "model"




def run_single_cross_experiment(
    seed: int = 42,
    source_split_seed: int = 42,
    experiment_mode: str = "adapted",
    learning_rate: float = 1e-3,
    batch_size: int = 20,
    kappa1: float = 1.0,
    kappa2: float = 0.05,
    kappa3: float = 0.2,
    min_epochs: int = 20,
    max_epochs: int = 200,
    rmse_threshold: float | None = 0.05,
    early_stopping_epochs: int | None = 30,
    min_delta: float = 1e-4,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
    mat_path: str | Path = OXFORD_MAT_PATH,
    metadata_path: str | Path = NASA_METADATA_PATH,
    output_dir: str | Path = MODELS_DIR,
    save_outputs: bool = True,
    save_checkpoint: bool = True,
    make_plots: bool = True,
    show_plots: bool = False,
    verbose: bool = True,
    adapt_fraction: float = 0.70,
    evaluate_test: bool = False,
) -> dict:
    """Use the original cross model and losses with a per-cell target holdout.

    Only the earliest ceil(n * adapt_fraction) Oxford rows per cell enter the
    target loader, including the original one fresh-cycle anchor per cell.
    Oxford SOH labels never enter training or checkpoint selection: the NASA
    source validation RMSE selects the best model and controls early stopping.

    After training, report adaptation metrics only by default. The reserved
    test tensors are never forwarded through the model unless evaluate_test
    is explicitly enabled. Saved split CSVs identify every reserved sample.
    """
    if not 1 <= min_epochs <= max_epochs:
        raise ValueError("Require 1 <= min_epochs <= max_epochs.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not np.isfinite(adapt_fraction) or not 0 < adapt_fraction < 1:
        raise ValueError("adapt_fraction must be finite and strictly between 0 and 1.")
    if experiment_mode not in {"adapted", "source_only"}:
        raise ValueError("experiment_mode must be 'adapted' or 'source_only'.")
    if experiment_mode == "source_only":
        kappa2 = 0.0
        kappa3 = 0.0

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    if save_outputs or save_checkpoint:
        output_dir.mkdir(parents=True, exist_ok=True)

    def tag(value: float) -> str:
        return str(value).replace(".", "p")

    run_name = (
        f"cross_nasa_to_oxford_{experiment_mode}_chrono_adapt{tag(adapt_fraction)}"
        f"_all_cells_v{tag(v_min)}_{tag(v_max)}_dv{tag(delta_v)}"
        f"_k1_{tag(kappa1)}_k2_{tag(kappa2)}_k3_{tag(kappa3)}_seed{seed}"
    )
    checkpoint_path = output_dir / f"{run_name}.pt"
    history_path = output_dir / f"{run_name}_history.csv"
    predictions_path = output_dir / f"{run_name}_adaptation_predictions.csv"
    per_cell_path = output_dir / f"{run_name}_adaptation_per_cell_metrics.csv"
    test_predictions_path = output_dir / f"{run_name}_test_predictions.csv"
    test_per_cell_path = output_dir / f"{run_name}_test_per_cell_metrics.csv"
    split_path = output_dir / f"{run_name}_target_split.csv"
    split_summary_path = output_dir / f"{run_name}_target_split_summary.csv"
    summary_path = output_dir / "cross_chrono_experiment_summary.csv"
    rmse_plot_path = output_dir / f"{run_name}_rmse.png"
    loss_plot_path = output_dir / f"{run_name}_losses.png"
    target_plot_path = output_dir / f"{run_name}_adaptation_curves.png"

    data = build_cross_dataset(
        mat_path=mat_path, metadata_path=metadata_path,
        v_min=v_min, v_max=v_max, delta_v=delta_v,
    )
    dataset_summary = summarize_cross_dataset(data)
    x_source_all, y_source_all = data["x_source"], data["y_source"]
    x_target_all = data["x_target"]
    target_first_cycle_mask = data["target_first_cycle_mask"]
    tgt_df = data["tgt_df"].copy().reset_index(drop=True)
    input_length = x_source_all.shape[-1]

    adapt_idx, test_idx = chronological_target_split(tgt_df, adapt_fraction)
    x_target_adapt, x_target_test = x_target_all[adapt_idx], x_target_all[test_idx]
    target_adapt_mask = target_first_cycle_mask[adapt_idx]
    tgt_df_adapt = tgt_df.iloc[adapt_idx].copy().reset_index(drop=True)
    tgt_df_test = tgt_df.iloc[test_idx].copy().reset_index(drop=True)
    if target_first_cycle_mask[test_idx].any():
        raise ValueError("Every fresh-cycle anchor must belong to the adaptation split.")

    # Persist sample identities without test labels, curves, or predictions.
    split_df = tgt_df[["cell_id", "cycle_name", "cycle_number"]].copy()
    split_df.insert(0, "target_index", np.arange(len(tgt_df)))
    split_df["split"] = "test"
    split_df.loc[adapt_idx, "split"] = "adaptation"
    split_rows = []
    for cell_id, frame in tgt_df.groupby("cell_id", sort=True):
        adapt = tgt_df_adapt.loc[tgt_df_adapt["cell_id"] == cell_id]
        test = tgt_df_test.loc[tgt_df_test["cell_id"] == cell_id]
        split_rows.append({
            "cell_id": cell_id, "total_count": len(frame),
            "adaptation_count": len(adapt), "test_count": len(test),
            "adaptation_first_cycle": adapt["cycle_number"].min(),
            "adaptation_last_cycle": adapt["cycle_number"].max(),
            "test_first_cycle": test["cycle_number"].min(),
            "test_last_cycle": test["cycle_number"].max(),
        })
    split_summary_df = pd.DataFrame(split_rows)
    dataset_summary.update({
        "adapt_fraction": adapt_fraction,
        "target_adaptation_count": len(adapt_idx),
        "target_test_count": len(test_idx),
        "target_adaptation_counts_per_cell": tgt_df_adapt.groupby("cell_id").size().to_dict(),
        "target_test_counts_per_cell": tgt_df_test.groupby("cell_id").size().to_dict(),
    })
    if save_outputs or save_checkpoint:
        split_df.to_csv(split_path, index=False)
        split_summary_df.to_csv(split_summary_path, index=False)

    x_train, y_train, x_val, y_val = split_source_train_val(
        x_source_all, y_source_all, train_ratio=2.0 / 3.0, seed=source_split_seed,
    )
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("NASA source must provide nonempty training and validation splits.")
    source_train_loader = DataLoader(
        SourceDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False,
    )
    source_val_loader = DataLoader(
        SourceDataset(x_val, y_val), batch_size=batch_size, shuffle=False, drop_last=False,
    )
    # No reserved test curves or true Oxford SOH are exposed to the trainer.
    target_train_loader = DataLoader(
        TargetDataset(x_target_adapt, target_adapt_mask),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )

    model = SimpleAdaptDNN(
        in_channels=1, input_length=input_length,
        conv_channels=(32, 32, 32, 32, 32, 32),
        kernel_sizes=(5, 5, 3, 3, 3, 3), strides=(1, 1, 1, 1, 1, 1),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if verbose:
        print("Run name:", run_name)
        print("Device:", device)
        print("Dataset summary:", dataset_summary)
        print("NASA train / validation:", len(x_train), "/", len(x_val))
        print("Oxford adaptation / reserved test:", len(adapt_idx), "/", len(test_idx))
        print(split_summary_df.to_string(index=False))
        print("Reserved test evaluation:", "enabled" if evaluate_test else "deferred")

    best_val_rmse, best_epoch = float("inf"), 0
    best_state_dict = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        train_metrics = train_one_epoch(
            model=model, source_loader=source_train_loader, target_loader=target_train_loader,
            optimizer=optimizer, device=device, kappa1=kappa1, kappa2=kappa2, kappa3=kappa3,
        )
        val_metrics = source_val(model, source_val_loader, device)
        train_rmse, val_rmse = train_metrics["source_rmse"], val_metrics["source_rmse"]
        history.append({
            "epoch": epoch, "train_loss": train_metrics["loss"],
            "f1": train_metrics["f1"], "f2": train_metrics["f2"], "f3": train_metrics["f3"],
            "train_rmse": train_rmse, "val_rmse": val_rmse,
        })
        if val_rmse < best_val_rmse - min_delta:
            best_val_rmse, best_epoch = val_rmse, epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if save_checkpoint:
                torch.save(best_state_dict, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if verbose and (epoch <= 5 or epoch % 10 == 0):
            print(
                f"Epoch {epoch}/{max_epochs} | Train J: {train_metrics['loss']:.6f} | "
                f"f1={train_metrics['f1']:.6f} | f2={train_metrics['f2']:.6f} | "
                f"f3={train_metrics['f3']:.6f} | "
                f"Train RMSE={train_rmse:.6f} | NASA val RMSE={val_rmse:.6f}"
            )
        if (
            rmse_threshold is not None and epoch >= min_epochs
            and train_rmse < rmse_threshold and val_rmse < rmse_threshold
        ):
            if verbose:
                print(f"Stopping at epoch {epoch}: NASA train and validation RMSE below threshold.")
            break
        if (
            early_stopping_epochs is not None and epoch >= min_epochs
            and epochs_without_improvement >= early_stopping_epochs
        ):
            if verbose:
                print(f"Stopping at epoch {epoch}: NASA validation RMSE has stopped improving.")
            break

    if best_state_dict is None:
        raise RuntimeError("No best model state was recorded during cross-dataset training.")
    history_df = pd.DataFrame(history)
    model.load_state_dict(best_state_dict)
    evaluator = evaluate_target_source_path if experiment_mode == "source_only" else evaluate_target
    # Oxford labels are used only after training and NASA checkpoint selection.
    adaptation_eval = evaluator(model, x_target_adapt, tgt_df_adapt, device)
    target_results = adaptation_eval["target_results"]
    per_cell_df = adaptation_eval["per_battery_df"].rename(columns={"battery_id": "cell_id"})
    test_eval = None
    test_per_cell_df = None
    if evaluate_test:
        test_eval = evaluator(model, x_target_test, tgt_df_test, device)
        test_per_cell_df = test_eval["per_battery_df"].rename(columns={"battery_id": "cell_id"})

    if save_outputs:
        history_df.to_csv(history_path, index=False)
        target_results.to_csv(predictions_path, index=False)
        per_cell_df.to_csv(per_cell_path, index=False)
        if test_eval is not None:
            test_eval["target_results"].to_csv(test_predictions_path, index=False)
            test_per_cell_df.to_csv(test_per_cell_path, index=False)
        summary_row = {
            "run_name": run_name, "source_dataset": "NASA", "target_dataset": "Oxford",
            "experiment_mode": experiment_mode,
            "adaptation_mode": "none" if experiment_mode == "source_only" else "chronological_early_target",
            "adapt_fraction": adapt_fraction, "test_evaluated": evaluate_test,
            "seed": seed, "source_split_seed": source_split_seed,
            "learning_rate": learning_rate, "batch_size": batch_size,
            "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3,
            "min_epochs": min_epochs, "max_epochs": max_epochs,
            "rmse_threshold": rmse_threshold, "early_stopping_epochs": early_stopping_epochs,
            "min_delta": min_delta, "v_min": v_min, "v_max": v_max, "delta_v": delta_v,
            "mat_path": str(mat_path), "metadata_path": str(metadata_path),
            "threshold_length": input_length, "source_count": len(x_source_all),
            "source_train_count": len(x_train), "source_val_count": len(x_val),
            "source_battery_count": dataset_summary["source_battery_count"],
            "target_count": len(x_target_all), "target_adaptation_count": len(adapt_idx),
            "target_test_count": len(test_idx),
            "target_cell_count": len(dataset_summary["target_cells"]),
            "target_cell_ids": ",".join(dataset_summary["target_cells"]),
            "target_anchor_count": int(target_adapt_mask.sum().item()),
            "best_source_val_rmse": float(best_val_rmse), "best_epoch": best_epoch,
            "epochs_trained": len(history_df),
            "final_train_rmse": float(history_df["train_rmse"].iloc[-1]),
            "final_val_rmse": float(history_df["val_rmse"].iloc[-1]),
            "checkpoint_path": str(checkpoint_path) if save_checkpoint else "",
            "history_csv": str(history_path), "adaptation_predictions_csv": str(predictions_path),
            "adaptation_per_cell_metrics_csv": str(per_cell_path),
            "target_split_csv": str(split_path), "target_split_summary_csv": str(split_summary_path),
            "test_predictions_csv": str(test_predictions_path) if evaluate_test else "",
            "test_per_cell_metrics_csv": str(test_per_cell_path) if evaluate_test else "",
        }
        for split_name, evaluation in (("adaptation", adaptation_eval), ("test", test_eval)):
            for metric in ("rmse", "mae", "max_ae", "pct_ae_le_3pct", "pct_ae_le_5pct"):
                summary_row[f"{split_name}_{metric}"] = evaluation[metric] if evaluation else None
        summary_df = pd.DataFrame([summary_row])
        if summary_path.exists():
            previous = pd.read_csv(summary_path)
            previous = previous.loc[previous["run_name"] != run_name]
            summary_df = pd.concat([previous, summary_df], ignore_index=True)
        summary_df.to_csv(summary_path, index=False)

    if make_plots:
        make_experiment_plots(
            history_df, target_results, rmse_plot_path, loss_plot_path, target_plot_path,
            save_outputs=save_outputs, show_plots=show_plots,
        )
    if verbose:
        print(f"Best NASA validation RMSE: {best_val_rmse:.6f} at epoch {best_epoch}")
        print(
            f"Oxford adaptation RMSE: {adaptation_eval['rmse']:.6f} | "
            f"MAE: {adaptation_eval['mae']:.6f}"
        )
        print("Per-cell Oxford adaptation evaluation:")
        print(per_cell_df.to_string(index=False))
        if test_eval is not None:
            print(f"Oxford final test RMSE: {test_eval['rmse']:.6f} | MAE: {test_eval['mae']:.6f}")
            print(test_per_cell_df.to_string(index=False))
        else:
            print(f"Reserved {len(test_idx)} Oxford rows for a later final test; test metrics deferred.")
        if save_outputs or save_checkpoint:
            print("Output directory:", output_dir)

    return {
        "run_name": run_name, "device": str(device), "model": model,
        "dataset_summary": dataset_summary,
        "best_val_rmse": float(best_val_rmse), "best_epoch": best_epoch,
        "history_df": history_df, "adaptation_eval": adaptation_eval, "test_eval": test_eval,
        # Legacy target result keys refer only to the adaptation partition.
        "target_eval": adaptation_eval, "target_results": target_results, "per_cell_df": per_cell_df,
        "test_per_cell_df": test_per_cell_df,
        "x_source_all": x_source_all, "y_source_all": y_source_all,
        "x_target_all": x_target_all, "target_first_cycle_mask": target_first_cycle_mask,
        "x_target_adapt": x_target_adapt, "target_adapt_mask": target_adapt_mask,
        "x_target_test": x_target_test, "adapt_idx": adapt_idx, "test_idx": test_idx,
        "src_df": data["src_df"], "tgt_df": tgt_df,
        "tgt_df_adapt": tgt_df_adapt, "tgt_df_test": tgt_df_test,
        "split_df": split_df, "split_summary_df": split_summary_df,
        "checkpoint_path": str(checkpoint_path) if save_checkpoint else "",
        "history_path": str(history_path) if save_outputs else "",
        "target_results_path": str(predictions_path) if save_outputs else "",
        "per_cell_metrics_path": str(per_cell_path) if save_outputs else "",
        "test_results_path": str(test_predictions_path) if save_outputs and evaluate_test else "",
        "test_per_cell_metrics_path": str(test_per_cell_path) if save_outputs and evaluate_test else "",
        "split_path": str(split_path) if save_outputs or save_checkpoint else "",
        "split_summary_path": str(split_summary_path) if save_outputs or save_checkpoint else "",
        "summary_path": str(summary_path) if save_outputs else "",
    }


if __name__ == "__main__":
    run_single_cross_experiment()
