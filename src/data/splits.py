import numpy as np
import pandas as pd

def chronological_target_split(
    tgt_df: pd.DataFrame,
    adapt_fraction: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Return adaptation/test row positions, ordered by cycle within each cell.

    Use ceil(n * adapt_fraction) of each cell's usable characterization rows
    for adaptation. Positions refer to the input row order, regardless of its
    dataframe index, so they can index both the aligned tensor and df.iloc.
    Every cell must retain at least one adaptation row and one test row.
    """
    if not np.isfinite(adapt_fraction) or not 0 < adapt_fraction < 1:
        raise ValueError("adapt_fraction must be finite and strictly between 0 and 1.")
    required = ["cell_id", "cycle_number"]
    if not set(required).issubset(tgt_df.columns):
        raise ValueError("tgt_df must contain cell_id and cycle_number columns.")
    if tgt_df.empty or tgt_df[required].isna().any().any():
        raise ValueError("Target rows must be nonempty with valid cell IDs and cycle numbers.")
    if not np.isfinite(tgt_df["cycle_number"].to_numpy(dtype=float)).all():
        raise ValueError("Target cycle numbers must be finite.")

    adapt_indices, test_indices = [], []
    sort_columns = ["cycle_number"]
    if "cycle_name" in tgt_df.columns:
        sort_columns.append("cycle_name")
    for cell_id, frame in tgt_df.reset_index(drop=True).groupby("cell_id", sort=True):
        frame = frame.sort_values(sort_columns, kind="stable")
        n_adapt = max(1, int(np.ceil(len(frame) * adapt_fraction)))
        if n_adapt >= len(frame):
            raise ValueError(
                f"{cell_id}: {len(frame)} usable rows cannot provide both adaptation "
                f"and test data with adapt_fraction={adapt_fraction}."
            )
        adapt_indices.extend(frame.index[:n_adapt].tolist())
        test_indices.extend(frame.index[n_adapt:].tolist())

    return np.asarray(adapt_indices, dtype=np.int64), np.asarray(test_indices, dtype=np.int64)
