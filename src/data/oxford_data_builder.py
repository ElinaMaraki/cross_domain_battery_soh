import re

from typing import List, Tuple

import numpy as np

import pandas as pd

import scipy.io

def load_oxford_mat(mat_path: str) -> dict:
    """
    Load the Oxford Battery Degradation Dataset 1 .mat file.

    Returns a nested dict with top-level keys like:
        Cell1, Cell2, ..., Cell8
    """
    return scipy.io.loadmat(mat_path, simplify_cells=True)

def get_cell_keys(mat: dict) -> List[str]:
    """Return sorted cell keys like ['Cell1', ..., 'Cell8']."""
    return sorted([k for k in mat.keys() if k.startswith("Cell")], key=lambda s: int(re.search(r"(\d+)", s).group(1)))

def sorted_cycle_names(cell_dict: dict) -> List[str]:
    """Sort cycle names like cyc0000, cyc0100, cyc0200, ... numerically."""
    return sorted(cell_dict.keys(), key=lambda s: int(re.search(r"(\d+)", s).group(1)))

def discharge_capacity_from_c1dc(c1dc: dict) -> float:
    """
    Compute discharge capacity (mAh) from the C1dc block.

    The Oxford file stores q for discharge as a cumulative quantity that can
    decrease from 0 to a negative value. Using abs(max - min) handles both
    decreasing and increasing conventions robustly.
    """
    q = np.asarray(c1dc["q"], dtype=float)
    return float(np.abs(q.max() - q.min()))

def first_crossing_interp(x: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """
    Interpolate y at the first threshold crossing of x from below to above.

    Parameters
    ----------
    x : np.ndarray
        Typically voltage.
    y : np.ndarray
        Typically cumulative charge.
    threshold : float
        Voltage threshold.

    Returns
    -------
    float
        Interpolated y value at the first crossing, or np.nan if no crossing.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2 or len(y) < 2:
        return np.nan

    if x[0] >= threshold:
        return float(y[0])

    idx = np.where((x[:-1] < threshold) & (x[1:] >= threshold))[0]
    if len(idx) == 0:
        return np.nan

    j = idx[0]
    x0, x1 = x[j], x[j + 1]
    y0, y1 = y[j], y[j + 1]

    if x1 == x0:
        return float(y1)

    alpha = (threshold - x0) / (x1 - x0)
    return float(y0 + alpha * (y1 - y0))

def partial_charge_vector_from_c1ch(
    c1ch: dict,
    q0_mAh: float,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
) -> Tuple[np.ndarray | None, np.ndarray | None]:
    """
    Build the paper-style partial charging feature vector from the 1C charge block.

    For Oxford Dataset 1, the paper uses a 500 mV window from 3.5 V to 4.0 V.

    Parameters
    ----------
    c1ch : dict
        Charge block with fields t, v, q, T.
    q0_mAh : float
        Initial capacity for the cell in mAh.
    v_min, v_max, delta_v : float
        Voltage window definition.

    Returns
    -------
    thresholds : np.ndarray or None
        Voltage thresholds.
    q_norm : np.ndarray or None
        Normalized cumulative charge feature vector.
    """
    v = np.asarray(c1ch["v"], dtype=float)
    q = np.asarray(c1ch["q"], dtype=float)

    if len(v) < 2 or len(q) < 2:
        return None, None

    # sort by voltage to handle tiny non-monotonicities safely
    order = np.argsort(v)
    v = v[order]
    q = q[order]

    thresholds = np.arange(v_min, v_max + 1e-12, delta_v)

    q_start = first_crossing_interp(v, q, v_min)
    if np.isnan(q_start):
        return None, None

    q_vals = np.array([first_crossing_interp(v, q, thr) for thr in thresholds], dtype=float)
    if np.any(np.isnan(q_vals)):
        return None, None

    q_rel_mAh = q_vals - q_start
    q_norm = q_rel_mAh / q0_mAh

    return thresholds.astype(np.float32), q_norm.astype(np.float32)

def build_oxford_cell_dataframe(
    mat: dict,
    cell_key: str,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
) -> pd.DataFrame:
    """
    Build one dataframe for one cell.

    Each row corresponds to one characterization cycle and contains:
        cell_id, cycle_name, cycle_number, Q0_mAh, Qn_mAh, SOH, thresholds, curve
    """
    cell = mat[cell_key]
    cyc_names = sorted_cycle_names(cell)

    if not cyc_names:
        raise ValueError(f"No cycles found for {cell_key}")

    # Use the earliest characterization cycle as Q0 reference
    first_cycle = cell[cyc_names[0]]
    q0_mAh = discharge_capacity_from_c1dc(first_cycle["C1dc"])

    rows = []
    for cyc_name in cyc_names:
        cyc = cell[cyc_name]

        if "C1ch" not in cyc or "C1dc" not in cyc:
            continue

        c1ch = cyc["C1ch"]
        c1dc = cyc["C1dc"]

        qn_mAh = discharge_capacity_from_c1dc(c1dc)
        soh = qn_mAh / q0_mAh if q0_mAh > 0 else np.nan

        thresholds, curve = partial_charge_vector_from_c1ch(
            c1ch=c1ch,
            q0_mAh=q0_mAh,
            v_min=v_min,
            v_max=v_max,
            delta_v=delta_v,
        )

        if thresholds is None or curve is None:
            continue

        cycle_number = int(re.search(r"(\d+)", cyc_name).group(1))

        rows.append(
            {
                "cell_id": cell_key,
                "cycle_name": cyc_name,
                "cycle_number": cycle_number,
                "Q0_mAh": float(q0_mAh),
                "Qn_mAh": float(qn_mAh),
                "SOH": float(soh),
                "thresholds": thresholds,
                "curve": curve,
            }
        )

    if not rows:
        raise ValueError(f"No valid feature rows built for {cell_key}")

    return pd.DataFrame(rows)

def build_all_cells_dataframe(
    mat_path: str,
    v_min: float = 3.5,
    v_max: float = 4.0,
    delta_v: float = 0.01,
) -> pd.DataFrame:
    """
    Build one combined dataframe for all Oxford cells.
    """
    mat = load_oxford_mat(mat_path)
    cell_keys = get_cell_keys(mat)

    frames = []
    for cell_key in cell_keys:
        df = build_oxford_cell_dataframe(
            mat=mat,
            cell_key=cell_key,
            v_min=v_min,
            v_max=v_max,
            delta_v=delta_v,
        )
        frames.append(df)

    return pd.concat(frames, ignore_index=True)
