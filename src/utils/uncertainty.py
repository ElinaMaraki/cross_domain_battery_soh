import numpy as np

def gaussian_nll(
    y_true,
    pred_mean,
    pred_std,
    std_floor=0.01,
):
    """
    Gaussian negative log-likelihood per sample.

    std_floor prevents zero uncertainty when only one retained
    swarm member is available.
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_mean = np.asarray(pred_mean, dtype=np.float64).reshape(-1)
    pred_std = np.asarray(pred_std, dtype=np.float64).reshape(-1)

    if not (y_true.shape == pred_mean.shape == pred_std.shape):
        raise ValueError("y_true, pred_mean, and pred_std must have equal shapes")

    variance = np.maximum(pred_std**2, std_floor**2)

    nll_per_sample = (
        0.5 * np.log(2.0 * np.pi * variance)
        + 0.5 * ((y_true - pred_mean) ** 2) / variance
    )

    return {
        "mean_nll": float(np.mean(nll_per_sample)),
        "nll_per_sample": nll_per_sample,
        "effective_std": np.sqrt(variance),
    }

def uncertainty_error_correlation(y_true, pred_mean, pred_std):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_mean = np.asarray(pred_mean, dtype=np.float64).reshape(-1)
    pred_std = np.asarray(pred_std, dtype=np.float64).reshape(-1)

    if not (y_true.shape == pred_mean.shape == pred_std.shape):
        raise ValueError("y_true, pred_mean, and pred_std must have equal shapes")

    valid = np.isfinite(y_true) & np.isfinite(pred_mean) & np.isfinite(pred_std)
    if valid.sum() < 2:
        return np.nan

    absolute_error = np.abs(y_true[valid] - pred_mean[valid])
    valid_std = pred_std[valid]

    if np.std(valid_std) == 0 or np.std(absolute_error) == 0:
        return np.nan

    return float(np.corrcoef(valid_std, absolute_error)[0, 1])

def interval_coverage(y_true, pred_mean, pred_std, z=1.96):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_mean = np.asarray(pred_mean, dtype=np.float64).reshape(-1)
    pred_std = np.asarray(pred_std, dtype=np.float64).reshape(-1)

    if not (y_true.shape == pred_mean.shape == pred_std.shape):
        raise ValueError("y_true, pred_mean, and pred_std must have equal shapes")
    if z <= 0:
        raise ValueError("z must be positive")

    valid = np.isfinite(y_true) & np.isfinite(pred_mean) & np.isfinite(pred_std)
    if not np.any(valid):
        raise ValueError("Cannot compute interval coverage without finite samples")

    lower = pred_mean[valid] - z * pred_std[valid]
    upper = pred_mean[valid] + z * pred_std[valid]

    return float(np.mean((y_true[valid] >= lower) & (y_true[valid] <= upper)) * 100.0)
