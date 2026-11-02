import numpy as np
import pandas as pd
import torch
from src.utils.metrics import regression_error_metrics

def evaluate_target(model, x_target_all, tgt_df, device):
    model.eval()

    with torch.no_grad():
        target_out = model(x_target_all.to(device), domain="T")
        y_pred = target_out["soh_hat"].cpu().squeeze().numpy()

    y_true = tgt_df["SOH"].to_numpy(dtype=np.float32)
    metrics = regression_error_metrics(y_true, y_pred)

    target_results = tgt_df[["cell_id", "cycle_name", "cycle_number", "SOH"]].copy()
    target_results["y_pred"] = y_pred
    target_results["AE"] = np.abs(target_results["SOH"] - target_results["y_pred"])

    per_battery_rows = []
    for bid, g in target_results.groupby("cell_id"):
        m = regression_error_metrics(
            g["SOH"].to_numpy(dtype=np.float32),
            g["y_pred"].to_numpy(dtype=np.float32),
        )
        per_battery_rows.append({
            "battery_id": bid,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "max_ae": m["max_ae"],
            "pct_ae_le_3pct": m["pct_ae_le_3pct"],
            "pct_ae_le_5pct": m["pct_ae_le_5pct"],
        })

    per_battery_df = pd.DataFrame(per_battery_rows)

    return {
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "max_ae": metrics["max_ae"],
        "pct_ae_le_3pct": metrics["pct_ae_le_3pct"],
        "pct_ae_le_5pct": metrics["pct_ae_le_5pct"],
        "y_true": y_true,
        "y_pred": y_pred,
        "target_results": target_results,
        "per_battery_df": per_battery_df,
    }

def evaluate_target_source_path(
    model,
    x_target_all,
    tgt_df,
    device,
):
    model.eval()

    with torch.no_grad():
        target_out = model(
            x_target_all.to(device),
            domain="S",
        )
        y_pred = (
            target_out["soh_hat"]
            .cpu()
            .squeeze()
            .numpy()
        )

    y_true = tgt_df["SOH"].to_numpy(dtype=np.float32)

    from src.utils.metrics import regression_error_metrics

    metrics = regression_error_metrics(y_true, y_pred)

    target_results = tgt_df[
        ["cell_id", "cycle_name", "cycle_number", "SOH"]
    ].copy()

    target_results["y_pred"] = y_pred
    target_results["AE"] = np.abs(
        target_results["SOH"] - target_results["y_pred"]
    )

    rows = []

    for cell_id, g in target_results.groupby("cell_id"):
        m = regression_error_metrics(
            g["SOH"].to_numpy(dtype=np.float32),
            g["y_pred"].to_numpy(dtype=np.float32),
        )

        rows.append({
            "cell_id": cell_id,
            "rmse": m["rmse"],
            "mae": m["mae"],
            "max_ae": m["max_ae"],
            "pct_ae_le_3pct": m["pct_ae_le_3pct"],
            "pct_ae_le_5pct": m["pct_ae_le_5pct"],
        })

    return {
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "max_ae": metrics["max_ae"],
        "pct_ae_le_3pct": metrics["pct_ae_le_3pct"],
        "pct_ae_le_5pct": metrics["pct_ae_le_5pct"],
        "y_true": y_true,
        "y_pred": y_pred,
        "target_results": target_results,
        "per_battery_df": pd.DataFrame(rows),
    }
