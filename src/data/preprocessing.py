import numpy as np
import pandas as pd
from src.config import SOH_MAX, SOH_MIN

def compute_Q0_all_batteries(meta: pd.DataFrame, first_n: int = 10) -> np.ndarray:
    """
    Parameters
    ----------
    meta : metadata
        dataframe of batteries' information
    first_n : integer
        number of entries to check

    Returns
    ----------
    Returns array: [[battery_id, Q0], ...]
    Q0 = max Capacity over the first `first_n` *valid* discharge entries for that battery.
    """
    df = meta[(meta["type"] == "discharge") & (meta["battery_id"].notna())].copy()

    # Convert Capacity safely: '[]' -> NaN, strings -> floats
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

    # Keep only valid capacities
    df = df.dropna(subset=["Capacity"])
    df = df[df["Capacity"] > 0]

    if df.empty:
        raise ValueError("No valid discharge capacities found.")

    # Chronological within each battery with test ID
    df = df.sort_values(["battery_id", "test_id"])

    rows = []
    for bid, g in df.groupby("battery_id", sort=True):
        q0 = float(g["Capacity"].iloc[:first_n].max())
        rows.append((bid, q0))

    return np.array(rows, dtype=object)

def discharge_SOH(discharge_df: pd.DataFrame, Q0_lookup):
    # Calculate SOH = current_capacity / initial_capacity
    discharge_df['SOH'] = discharge_df['Capacity'] / discharge_df['battery_id'].map(Q0_lookup)

    # Filter out outliers
        # Alternative Filter Capacity >= 0.2 * Q0
    discharge_df = discharge_df[
        (discharge_df['SOH'] > SOH_MIN) &
        (discharge_df['SOH'] < SOH_MAX)
        ]
    return discharge_df

def first_crossing_interp(x, y, threshold):
    """
    Parameters
    ----------
    x: 1D array-like
        voltage
    y: 1D array-like
        cumulative charge
    threshold: float
        threshold for 'Vmin'

    Returns
    ----------
    Returns the interpolated cum_Q-value at the first time voltage crosses 'Vmin'
    from below to above.

    Linear interpolation gives more precise estimate of the charge at the Vmin rather than just taking y[j+1].
    Threshold detection: find when a signal crosses a threshold with sub-sample precision.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    # If voltage already at or above Vmin at the first sample
    if x[0] >= threshold:
        return y[0]

    # Find first crossing
    idx = np.where((x[:-1] < threshold) & (x[1:] >= threshold))[0]
    if len(idx) == 0:
        return np.nan  # threshold not reached

    j = idx[0]
    x0, x1 = x[j], x[j + 1] # voltage before and after reaching Vmin
    y0, y1 = y[j], y[j + 1] # corresponding charge values

    # Linear interpolation
    if x1 == x0:
        return y1

    alpha = (threshold - x0) / (x1 - x0)
    return y0 + alpha * (y1 - y0)

def partial_charging_curve_features(time_s, voltage_v, current_a,
                                    Q_init_ah, V_min, delta_V, K, enforce_monotonic_voltage=True):
    """
    Compute the paper's q vector:
        q = [Q_0/Q, Q_1/Q, ..., Q_K/Q]

    Parameters
    ----------
    time_s : array-like
        Time in seconds
    voltage_v : array-like
        Voltage samples
    current_a : array-like
        Current samples (A)
    Q_init_ah : float
        Initial capacity Q in Ah
    V_min : float
        Lower voltage limit
    delta_V : float
        Voltage step
    K : int
        Number of intervals

    Returns
    -------
    thresholds : np.ndarray
        Voltage thresholds [V_min, V_min+delta_V, ..., V_min+K*delta_V]
    q_norm : np.ndarray
        Normalized feature vector
    q_ah : np.ndarray
        Raw cumulative charge values in Ah
    """
    t = np.asarray(time_s, dtype=float)
    V = np.asarray(voltage_v, dtype=float)
    I = np.asarray(current_a, dtype=float)

    if not (len(t) == len(V) == len(I)):
        raise ValueError("time, voltage, and current must have the same length")
    if len(t) < 2:
        raise ValueError("Need at least 2 samples")

    # Sort by time just in case
    order = np.argsort(t)
    t = t[order]
    V = V[order]
    I = I[order]

    # Numerical integration of |I(t)| dt using trapezoidal rule
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("time must be strictly increasing")

    dQ_as = 0.5 * (np.abs(I[:-1]) + np.abs(I[1:])) * dt  # Ampere-seconds
    cum_Q_as = np.concatenate(([0.0], np.cumsum(dQ_as)))

    # Voltage thresholds
    thresholds = V_min + delta_V * np.arange(K + 1)

    # Charge at V_min (start of the window)
    Q_start_as = first_crossing_interp(V, cum_Q_as, V_min)
    if np.isnan(Q_start_as):
        return None, None, None
        # raise ValueError("Voltage never reaches V_min in this segment")

    # Charge at each threshold, relative to V_min
    Q_as = np.array([
        first_crossing_interp(V, cum_Q_as, thr) for thr in thresholds
    ])
    if np.any(np.isnan(Q_as)):
        return None, None, None

    Q_as = Q_as - Q_start_as

    # As -> Ah
    Q_ah = Q_as / 3600.0

    # Normalize by initial capacity Q
    q_norm = Q_ah / Q_init_ah

    return thresholds, q_norm, Q_ah

def extract_q_paper_style(
    fpath,
    Q0,
    V_MIN=3.5,
    V_MAX=4.2,
    delta_V=0.01,
    MIN_POINTS=10
):
    df = pd.read_csv(fpath)

    df = df[df["Current_charge"] > 0].copy()

    v = df["Voltage_measured"].to_numpy()
    t = df["Time"].to_numpy()
    I = df["Current_charge"].to_numpy()

    if len(v) < MIN_POINTS:
        return None, None

    K = int(round((V_MAX - V_MIN) / delta_V))

    thresholds, q_norm, _ = partial_charging_curve_features(
        time_s=t,
        voltage_v=v,
        current_a=I,
        Q_init_ah=Q0,
        V_min=V_MIN,
        delta_V=delta_V,
        K=K,
        enforce_monotonic_voltage=True
    )

    if thresholds is None:
        return None, None

    return thresholds, q_norm

def label_by_prev_charge(charge_df, discharge_df):
    """
    One-to-one pairing:
      for each discharge event, attach the previous charge curve in time (same battery),
      then resolve duplicate charge matches by keeping the closest discharge in test_id.
    """
    ch = charge_df[["battery_id", "test_id", "cycle_number", "thresholds", "curve"]].copy()
    dis = discharge_df[["battery_id", "test_id", "SOH"]].copy()

    ch["test_id"] = pd.to_numeric(ch["test_id"], errors="coerce")
    dis["test_id"] = pd.to_numeric(dis["test_id"], errors="coerce")

    ch = ch.dropna(subset=["battery_id", "test_id"])
    dis = dis.dropna(subset=["battery_id", "test_id", "SOH"])

    out = []
    for bid, gdis in dis.groupby("battery_id", sort=False):
        gch = ch[ch["battery_id"] == bid]
        if gch.empty:
            continue

        gdis = gdis.sort_values("test_id").copy().reset_index(drop=True)
        gch = gch.sort_values("test_id").copy().reset_index(drop=True)

        ch_ids = gch["test_id"].to_numpy()
        dis_ids = gdis["test_id"].to_numpy()

        # index of last charge strictly before each discharge
        idx = np.searchsorted(ch_ids, dis_ids, side="left") - 1
        ok = idx >= 0

        if not np.any(ok):
            continue

        paired_dis = gdis.loc[ok].copy().reset_index(drop=True)
        paired_ch = gch.iloc[idx[ok]].copy().reset_index(drop=True)

        merged = paired_ch.copy()
        merged["matched_discharge_test_id"] = paired_dis["test_id"].to_numpy()
        merged["y_soh"] = paired_dis["SOH"].to_numpy()

        # gap between matched charge and discharge
        merged["match_gap"] = (
            merged["matched_discharge_test_id"].to_numpy() - merged["test_id"].to_numpy()
        )

        # keep only the closest discharge for each charge curve
        merged = merged.sort_values(["test_id", "match_gap"])
        merged = merged.drop_duplicates(subset=["battery_id", "test_id"], keep="first")

        out.append(merged)

    labeled = pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    if labeled.empty:
        return labeled

    return labeled.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)

def drop_spike_dip_points(labeled_df: pd.DataFrame, threshold: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop isolated SOH spikes/dips that are far from both neighboring samples.
    """
    df = labeled_df.sort_values(["battery_id", "cycle_number"]).copy()
    df["prev_soh"] = df.groupby("battery_id")["y_soh"].shift(1)
    df["next_soh"] = df.groupby("battery_id")["y_soh"].shift(-1)

    df["is_outlier"] = (
        df["prev_soh"].notna()
        & df["next_soh"].notna()
        & (np.abs(df["y_soh"] - df["prev_soh"]) > threshold)
        & (np.abs(df["y_soh"] - df["next_soh"]) > threshold)
    )

    removed = df[df["is_outlier"]].copy()
    cleaned = df[~df["is_outlier"]].drop(columns=["prev_soh", "next_soh", "is_outlier"])
    return cleaned.reset_index(drop=True), removed.reset_index(drop=True)
