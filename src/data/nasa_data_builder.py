from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.loader import get_charge_cycles, get_discharge_cycles, load_metadata

from src.data.preprocessing import compute_Q0_all_batteries, discharge_SOH, label_by_prev_charge, drop_spike_dip_points

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NASA_METADATA_PATH = PROJECT_ROOT / "data" / "metadata.csv"

def curves_to_tensor(curve_series: pd.Series) -> torch.Tensor:
    """
    Convert equal-length curve arrays into [N, 1, L] float tensors.
    """
    if curve_series.empty:
        raise ValueError("No rows available to stack curves.")

    curves = [np.asarray(curve, dtype=np.float32) for curve in curve_series.to_list()]
    lengths = {len(curve) for curve in curves}
    if len(lengths) != 1:
        raise ValueError(f"Curves do not all have the same length: {sorted(lengths)}")

    x = np.stack(curves, axis=0)
    if not np.isfinite(x).all():
        raise ValueError("Curve tensor contains NaN or inf values.")

    x = x[:, None, :]
    return torch.tensor(x, dtype=torch.float32)

def validate_shared_thresholds(df: pd.DataFrame) -> np.ndarray:
    """
    Verify that every row uses the same voltage-threshold grid.

    Returns the shared threshold grid as float32.
    """
    if df.empty:
        raise ValueError("Cannot validate thresholds for an empty dataframe.")
    if "thresholds" not in df.columns:
        raise ValueError("Dataframe is missing a 'thresholds' column.")

    first = np.asarray(df.iloc[0]["thresholds"], dtype=np.float32)
    for idx, thresholds in df["thresholds"].items():
        current = np.asarray(thresholds, dtype=np.float32)
        if current.shape != first.shape or not np.allclose(current, first):
            raise ValueError(f"Threshold grid mismatch at dataframe index {idx}.")

    return first

def build_nasa_labeled_dataframe(
    metadata_path: str | Path = NASA_METADATA_PATH,
    metadata_df: pd.DataFrame | None = None,
    q0_first_n: int = 10,
    min_q0: float = 0.8,
    v_min: float = 3.5,
    v_max: float = 4.2,
    delta_v: float = 0.01,
    drop_zero_end_curves: bool = True,
    drop_spike_dips: bool = True,
    spike_dip_threshold: float = 0.15,
) -> dict:
    """
    Build the cleaned NASA labeled charge-curve dataframe from metadata/raw CSVs.

    The labels are assigned by pairing each discharge SOH with the immediately
    previous charge curve from the same battery.
    """
    if metadata_df is None:
        metadata_df = load_metadata(metadata_path)
    else:
        metadata_df = metadata_df.copy()

    q0_lookup = dict(compute_Q0_all_batteries(metadata_df, first_n=q0_first_n))
    q0_series = pd.Series(q0_lookup, dtype=float).sort_values()
    bad_batteries = set(q0_series[q0_series < min_q0].index)

    discharge_df = get_discharge_cycles(metadata_df)
    discharge_df = discharge_SOH(discharge_df, q0_lookup)

    charge_df = get_charge_cycles(
        metadata_df,
        q0_lookup,
        V_MIN=v_min,
        V_MAX=v_max,
        delta_V=delta_v,
    )

    # Drop Batteries with Q0 < 0.8
    # remove from Q0_lookup so you don't accidentally use them
    if bad_batteries:
        charge_df = charge_df[~charge_df["battery_id"].isin(bad_batteries)].copy()
        discharge_df = discharge_df[~discharge_df["battery_id"].isin(bad_batteries)].copy()
        for battery_id in bad_batteries:
            q0_lookup.pop(battery_id, None)

    # Keep only curves that actually contain positive accumulated charge over the selected voltage window
    if drop_zero_end_curves and not charge_df.empty:
        curve_ends = charge_df["curve"].apply(lambda x: float(np.asarray(x)[-1]))
        charge_df = charge_df[curve_ends > 0].copy()

    labeled_df = label_by_prev_charge(charge_df, discharge_df)

    dup_count = int(labeled_df.duplicated(subset=["battery_id", "test_id"]).sum())
    if dup_count > 0:
        raise ValueError(f"Found {dup_count} duplicate charge matches after label pairing.")

    # Remove isolated spike/dip SOH labels and keep a dataframe of what was removed
    removed_outliers = pd.DataFrame()
    if drop_spike_dips and not labeled_df.empty:
        labeled_df, removed_outliers = drop_spike_dip_points(
            labeled_df,
            threshold=spike_dip_threshold,
        )

    labeled_df = labeled_df.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)

    if labeled_df.empty:
        raise ValueError("No labeled NASA charge samples were built.")

    pairing_mean_gap = float(labeled_df["match_gap"].mean()) if "match_gap" in labeled_df.columns else np.nan
    pairing_max_gap = float(labeled_df["match_gap"].max()) if "match_gap" in labeled_df.columns else np.nan
    pairing_median_gap = float(labeled_df["match_gap"].median()) if "match_gap" in labeled_df.columns else np.nan
    labeled_count = int(len(labeled_df))

    return {
        "metadata_df": metadata_df,
        "charge_df": charge_df.reset_index(drop=True),
        "discharge_df": discharge_df.reset_index(drop=True),
        "labeled_df": labeled_df,
        "removed_outliers": removed_outliers,
        "q0_lookup": q0_lookup,
        "bad_batteries": sorted(bad_batteries),
        "pairing_mean_gap": pairing_mean_gap,
        "pairing_median_gap": pairing_median_gap,
        "pairing_max_gap": pairing_max_gap,
        "labeled_count": labeled_count,
    }
