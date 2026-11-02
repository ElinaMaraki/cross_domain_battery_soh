"""Train the NASA model with labeled NASA source and unlabeled Oxford target data.

Run from the project root: python3 -m scripts.cross.train_cross_model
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

from src.training.evaluation import evaluate_target
from src.utils.reproducibility import set_seed
from src.data.cross_dataset_builder import (
    NASA_METADATA_PATH,
    OXFORD_MAT_PATH,
    build_cross_dataset,
    summarize_cross_dataset,
)
from src.models.dnn import SimpleAdaptDNN
from src.training.evaluation import evaluate_target_source_path
from src.training.plots import make_experiment_plots
from src.training.dataloaders import SourceDataset, TargetDataset, split_source_train_val
from src.training.train import source_val, train_one_epoch

MODELS_DIR = PROJECT_ROOT / "runs" / "cross" / "model"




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
) -> dict:
    """Adapt on all Oxford inputs and eight anchors; validate on NASA labels only.

    Uses the same six-layer SimpleAdaptDNN, Adam optimizer, source split, loss
    functions, and stopping rules as the current NASA training entry point.
    Oxford SOH is read only during evaluation after restoring the best source
    validation checkpoint. This experiment uses the full Oxford target dataset
    for adaptation and does not create a chronological holdout.
    """
    if not 1 <= min_epochs <= max_epochs:
        raise ValueError("Require 1 <= min_epochs <= max_epochs.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    if save_outputs or save_checkpoint:
        output_dir.mkdir(parents=True, exist_ok=True)

    def tag(value: float) -> str:
        return str(value).replace(".", "p")

    if experiment_mode not in {"adapted", "source_only"}:
        raise ValueError(
            "experiment_mode must be 'adapted' or 'source_only'"
        )

    if experiment_mode == "source_only":
        kappa2 = 0.0
        kappa3 = 0.0

    run_name = (
        f"cross_nasa_to_oxford_{experiment_mode}_all_cells_v{tag(v_min)}_{tag(v_max)}_dv{tag(delta_v)}"
        f"_k1_{tag(kappa1)}_k2_{tag(kappa2)}_k3_{tag(kappa3)}_seed{seed}"
    )
    checkpoint_path = output_dir / f"{run_name}.pt"
    history_path = output_dir / f"{run_name}_history.csv"
    predictions_path = output_dir / f"{run_name}_target_predictions.csv"
    per_cell_path = output_dir / f"{run_name}_per_cell_metrics.csv"
    summary_path = output_dir / "cross_experiment_summary.csv"
    rmse_plot_path = output_dir / f"{run_name}_rmse.png"
    loss_plot_path = output_dir / f"{run_name}_losses.png"
    target_plot_path = output_dir / f"{run_name}_target_curves.png"

    data = build_cross_dataset(
        mat_path=mat_path,
        metadata_path=metadata_path,
        v_min=v_min,
        v_max=v_max,
        delta_v=delta_v,
    )
    dataset_summary = summarize_cross_dataset(data)
    x_source_all, y_source_all = data["x_source"], data["y_source"]
    x_target_all = data["x_target"]
    target_first_cycle_mask = data["target_first_cycle_mask"]
    tgt_df = data["tgt_df"].copy().reset_index(drop=True)
    input_length = x_source_all.shape[-1]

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
    # TargetDataset exposes only curves and anchor masks, never Oxford SOH.
    target_train_loader = DataLoader(
        TargetDataset(x_target_all, target_first_cycle_mask),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )

    model = SimpleAdaptDNN(
        in_channels=1,
        input_length=input_length,
        conv_channels=(32, 32, 32, 32, 32, 32),
        kernel_sizes=(5, 5, 3, 3, 3, 3),
        strides=(1, 1, 1, 1, 1, 1),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if verbose:
        print("Run name:", run_name)
        print("Device:", device)
        print("Dataset summary:", dataset_summary)
        print("NASA source:", tuple(x_source_all.shape), "labels:", tuple(y_source_all.shape))
        print("NASA train / validation:", len(x_train), "/", len(x_val))
        print("Oxford target:", tuple(x_target_all.shape))
        print("Target adaptation: all Oxford curves, one fresh-cycle anchor per cell")

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state_dict = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            source_loader=source_train_loader,
            target_loader=target_train_loader,
            optimizer=optimizer,
            device=device,
            kappa1=kappa1,
            kappa2=kappa2,
            kappa3=kappa3,
        )
        val_metrics = source_val(model, source_val_loader, device)
        train_rmse, val_rmse = train_metrics["source_rmse"], val_metrics["source_rmse"]
        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "f1": train_metrics["f1"], "f2": train_metrics["f2"], "f3": train_metrics["f3"],
            "train_rmse": train_rmse, "val_rmse": val_rmse,
        })
        if val_rmse < best_val_rmse - min_delta:
            best_val_rmse = val_rmse
            best_epoch = epoch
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
            rmse_threshold is not None
            and epoch >= min_epochs
            and train_rmse < rmse_threshold
            and val_rmse < rmse_threshold
        ):
            if verbose:
                print(f"Stopping at epoch {epoch}: NASA train and validation RMSE below threshold.")
            break
        if (
            early_stopping_epochs is not None
            and epoch >= min_epochs
            and epochs_without_improvement >= early_stopping_epochs
        ):
            if verbose:
                print(f"Stopping at epoch {epoch}: NASA validation RMSE has stopped improving.")
            break

    if best_state_dict is None:
        raise RuntimeError("No best model state was recorded during cross-dataset training.")
    history_df = pd.DataFrame(history)
    model.load_state_dict(best_state_dict)
    # Oxford true SOH is used only now, after training and checkpoint selection.
    if experiment_mode == "source_only":
        target_eval = evaluate_target_source_path(model, x_target_all, tgt_df, device)
    else:
        target_eval = evaluate_target(model, x_target_all, tgt_df, device)

    target_results = target_eval["target_results"]

    per_cell_df = target_eval["per_battery_df"].copy()

    if "battery_id" in per_cell_df.columns:
        per_cell_df = per_cell_df.rename(columns={"battery_id": "cell_id"})

    print("\nFirst Oxford prediction per cell:")
    for cell_id, g in target_results.groupby("cell_id", sort=True):
        g = g.sort_values(["cycle_number", "cycle_name"])
        first = g.iloc[0]
        print(
            f"{cell_id}: "
            f"true={first['SOH']:.4f}, "
            f"pred={first['y_pred']:.4f}"
        )

    if save_outputs:
        history_df.to_csv(history_path, index=False)
        target_results.to_csv(predictions_path, index=False)
        per_cell_df.to_csv(per_cell_path, index=False)
        summary_row = {
            "run_name": run_name,
            "source_dataset": "NASA", "target_dataset": "Oxford",
            "experiment_mode": experiment_mode,
            "adaptation_mode": (
                "none"
                if experiment_mode == "source_only"
                else "all_target_unlabeled"
            ),
            "seed": seed, "learning_rate": learning_rate, "batch_size": batch_size,
            "kappa1": kappa1, "kappa2": kappa2, "kappa3": kappa3,
            "min_epochs": min_epochs, "max_epochs": max_epochs,
            "rmse_threshold": rmse_threshold,
            "early_stopping_epochs": early_stopping_epochs, "min_delta": min_delta,
            "v_min": v_min, "v_max": v_max, "delta_v": delta_v,
            "mat_path": str(mat_path), "metadata_path": str(metadata_path),
            "threshold_length": input_length,
            "source_count": len(x_source_all),
            "source_train_count": len(x_train), "source_val_count": len(x_val),
            "source_battery_count": dataset_summary["source_battery_count"],
            "target_count": len(x_target_all),
            "target_cell_count": len(dataset_summary["target_cells"]),
            "target_cell_ids": ",".join(dataset_summary["target_cells"]),
            "target_anchor_count": dataset_summary["target_anchor_count"],
            "best_source_val_rmse": float(best_val_rmse), "best_epoch": best_epoch,
            "epochs_trained": len(history_df),
            "final_train_rmse": float(history_df["train_rmse"].iloc[-1]),
            "final_val_rmse": float(history_df["val_rmse"].iloc[-1]),
            "target_rmse": target_eval["rmse"], "target_mae": target_eval["mae"],
            "target_max_ae": target_eval["max_ae"],
            "target_pct_ae_le_3pct": target_eval["pct_ae_le_3pct"],
            "target_pct_ae_le_5pct": target_eval["pct_ae_le_5pct"],
            "checkpoint_path": str(checkpoint_path) if save_checkpoint else "",
            "history_csv": str(history_path), "target_predictions_csv": str(predictions_path),
            "per_cell_metrics_csv": str(per_cell_path),
        }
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
        print(f"Oxford target RMSE: {target_eval['rmse']:.6f} | MAE: {target_eval['mae']:.6f}")
        print("\nPer-cell Oxford evaluation:")
        print(per_cell_df.to_string(index=False))
        if save_outputs or save_checkpoint:
            print("Output directory:", output_dir)

    return {
        "run_name": run_name, "device": str(device), "dataset_summary": dataset_summary,
        "best_val_rmse": float(best_val_rmse), "best_epoch": best_epoch,
        "history_df": history_df, "target_eval": target_eval,
        "target_results": target_results, "per_cell_df": per_cell_df,
        "x_source_all": x_source_all, "y_source_all": y_source_all,
        "x_target_all": x_target_all, "target_first_cycle_mask": target_first_cycle_mask,
        "src_df": data["src_df"], "tgt_df": tgt_df,
        "checkpoint_path": str(checkpoint_path) if save_checkpoint else "",
        "history_path": str(history_path) if save_outputs else "",
        "target_results_path": str(predictions_path) if save_outputs else "",
        "per_cell_metrics_path": str(per_cell_path) if save_outputs else "",
        "summary_path": str(summary_path) if save_outputs else "",
    }


if __name__ == "__main__":
    run_single_cross_experiment(seed=42, experiment_mode="adapted")
