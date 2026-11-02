from pathlib import Path
import pandas as pd
import numpy as np
import torch

def load_teacher_predictions(
    teacher_csv: str | Path,
    tgt_df: pd.DataFrame,
) -> torch.Tensor:

    teacher_df = pd.read_csv(teacher_csv).copy()

    keys = [
        "cell_id",
        "cycle_name",
        "cycle_number",
    ]

    required = keys + [
        "y_pred_mean_retained",
    ]

    missing = set(required) - set(teacher_df.columns)

    if missing:
        raise ValueError(
            f"Teacher CSV missing columns: {sorted(missing)}"
        )

    target_meta = tgt_df[keys].copy()

    teacher_meta = teacher_df[
        keys + ["y_pred_mean_retained"]
    ].copy()

    for df in (target_meta, teacher_meta):
        df["cell_id"] = df["cell_id"].astype(str)
        df["cycle_name"] = df["cycle_name"].astype(str)
        df["cycle_number"] = (
            pd.to_numeric(
                df["cycle_number"],
                errors="raise",
            )
            .astype(int)
        )

    aligned = target_meta.merge(
        teacher_meta,
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if aligned["y_pred_mean_retained"].isna().any():
        raise ValueError(
            "Some target samples could not be matched "
            "to teacher predictions."
        )

    teacher_mean = torch.tensor(
        aligned["y_pred_mean_retained"].to_numpy(
            dtype=np.float32
        ),
        dtype=torch.float32,
    ).view(-1, 1)

    return teacher_mean
