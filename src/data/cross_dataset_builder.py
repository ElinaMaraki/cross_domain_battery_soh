from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.nasa_data_builder import NASA_METADATA_PATH, build_nasa_labeled_dataframe, curves_to_tensor, validate_shared_thresholds

from src.data.oxford_data_builder import build_all_cells_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OXFORD_MAT_PATH = PROJECT_ROOT / "data" / "Oxford_Battery_Degradation_Dataset_1.mat"

OXFORD_CELL_IDS = {f"Cell{i}" for i in range(1, 9)}

def build_cross_dataset(
    mat_path: str | Path = OXFORD_MAT_PATH,
    metadata_path: str | Path = NASA_METADATA_PATH,
    metadata_df: pd.DataFrame | None = None,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
) -> dict:
    """Build NASA -> Oxford tensors using the existing domain preprocessing.

    Every NASA sample surviving the normal preprocessing is labeled source.
    Every Oxford sample from Cell1 through Cell8 is target. Oxford SOH is kept
    for evaluation; only the earliest usable cycle per cell has y_soh = 1.

    With the default voltage grid, x_source is [N, 1, 51], y_source is [N, 1],
    and x_target is [N_target, 1, 51] (519 rows in the current Oxford file).
    The returned keys match the existing NASA and Oxford dataset builders.
    """
    if not (np.isfinite([v_min, v_max, delta_v]).all() and v_min < v_max and delta_v > 0):
        raise ValueError("Require finite v_min < v_max and delta_v > 0.")
    intervals = (v_max - v_min) / delta_v
    if not np.isclose(intervals, round(intervals)):
        raise ValueError("The voltage window must contain a whole number of delta_v steps.")

    # Calling the labeled builder directly keeps every usable NASA battery in
    # the source, without holding out any NASA battery as a target.
    nasa_built = build_nasa_labeled_dataframe(
        metadata_path=metadata_path,
        metadata_df=metadata_df,
        v_min=v_min,
        v_max=v_max,
        delta_v=delta_v,
    )
    nasa_df = nasa_built["labeled_df"].copy()
    oxford_df = build_all_cells_dataframe(
        mat_path=str(mat_path),
        v_min=v_min,
        v_max=v_max,
        delta_v=delta_v,
    ).copy()
    if nasa_df.empty or oxford_df.empty:
        raise ValueError("Both NASA source and Oxford target must contain usable samples.")
    if set(oxford_df["cell_id"]) != OXFORD_CELL_IDS:
        raise ValueError("Oxford target must contain all eight cells: Cell1 through Cell8.")

    nasa_df["SOH"] = nasa_df["y_soh"].astype(np.float32)
    nasa_df["y_soh"] = nasa_df["SOH"]
    nasa_df["cell_id"] = nasa_df["battery_id"]
    nasa_df["cycle_name"] = nasa_df["test_id"].astype(str)
    nasa_df["dataset"] = "NASA"
    oxford_df["dataset"] = "Oxford"

    order = ["cell_id", "cycle_number", "cycle_name"]
    nasa_df = nasa_df.sort_values(order).reset_index(drop=True)
    oxford_df = oxford_df.sort_values(order).reset_index(drop=True)
    sample_keys = ["cell_id", "cycle_name", "cycle_number"]
    for name, frame in (("NASA", nasa_df), ("Oxford", oxford_df)):
        if frame[sample_keys].isna().any().any() or frame.duplicated(sample_keys).any():
            raise ValueError(f"{name} contains missing or duplicate sample keys.")
        if not np.isfinite(frame["SOH"].to_numpy(dtype=np.float32)).all():
            raise ValueError(f"{name} contains non-finite SOH labels.")

    first_cycle_per_cell = (
        oxford_df.groupby("cell_id")["cycle_number"]
        .transform("min")
    )
    target_first_cycle_mask = torch.tensor(
        oxford_df["cycle_number"].to_numpy() == first_cycle_per_cell.to_numpy(),
        dtype=torch.bool,
    )
    anchor_mask = target_first_cycle_mask.numpy()
    anchor_counts = oxford_df.loc[anchor_mask].groupby("cell_id").size()
    if len(anchor_counts) != 8 or not anchor_counts.eq(1).all():
        raise ValueError("Expected exactly one fresh-cycle anchor per Oxford cell.")

    oxford_df["y_soh"] = np.nan
    oxford_df.loc[anchor_mask, "y_soh"] = 1.0
    all_df = pd.concat([nasa_df, oxford_df], ignore_index=True, sort=False)
    thresholds = validate_shared_thresholds(all_df)
    expected_thresholds = np.asarray(
        v_min + delta_v * np.arange(int(round(intervals)) + 1), dtype=np.float32
    )
    if thresholds.shape != expected_thresholds.shape or not np.allclose(thresholds, expected_thresholds):
        raise ValueError("The datasets do not share the requested voltage-threshold grid.")

    x_source = curves_to_tensor(nasa_df["curve"])
    y_source = torch.tensor(
        nasa_df["SOH"].to_numpy(dtype=np.float32)
    ).unsqueeze(1)
    x_target = curves_to_tensor(oxford_df["curve"])
    if x_source.shape[-1] != len(thresholds) or x_target.shape[-1] != len(thresholds):
        raise ValueError("Curve lengths must match the shared voltage-threshold grid.")

    return {
        "thresholds": thresholds,
        "x_source": x_source,
        "y_source": y_source,
        "x_target": x_target,
        "target_first_cycle_mask": target_first_cycle_mask,
        "src_df": nasa_df,
        "tgt_df": oxford_df,
        "all_df": all_df,
    }

def summarize_cross_dataset(dataset_dict: dict) -> dict:
    """Summarize domain membership, tensor sizes, and per-cell anchor counts."""
    target = dataset_dict["tgt_df"]
    anchors = target.loc[dataset_dict["target_first_cycle_mask"].numpy()]
    return {
        "source_dataset": "NASA",
        "target_dataset": "Oxford",
        "threshold_length": len(dataset_dict["thresholds"]),
        "source_count": len(dataset_dict["src_df"]),
        "source_battery_count": dataset_dict["src_df"]["battery_id"].nunique(),
        "target_count": len(target),
        "target_cells": sorted(target["cell_id"].unique().tolist()),
        "target_anchor_count": int(dataset_dict["target_first_cycle_mask"].sum().item()),
        "target_anchors_per_cell": anchors.groupby("cell_id").size().to_dict(),
    }
