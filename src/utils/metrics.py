import numpy as np

def regression_error_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    thresholds: tuple[float, ...] = (0.03, 0.05),
) -> dict[str, float]:
    """
    Compute SOH regression metrics used in the paper-style reports.

    SOH is represented as a fraction, so threshold 0.03 means 3% absolute
    SOH error.
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics for empty arrays")

    ae = np.abs(y_true - y_pred)
    metrics = {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(ae)),
        "max_ae": float(np.max(ae)),
    }

    for threshold in thresholds:
        percent = int(round(threshold * 100))
        metrics[f"pct_ae_le_{percent}pct"] = float(np.mean(ae <= threshold) * 100.0)

    return metrics
