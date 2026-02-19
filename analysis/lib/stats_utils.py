from __future__ import annotations

import numpy as np


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = float("nan") if denom == 0.0 else float(1.0 - np.sum(err**2) / denom)
    return {"rmse": rmse, "mae": mae, "r2": r2}


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        nan = (float("nan"), float("nan"))
        return {"delta_rmse": nan, "delta_mae": nan, "delta_r2": nan}

    d_rmse: list[float] = []
    d_mae: list[float] = []
    d_r2: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        ma = metric_summary(yt, pa)
        mb = metric_summary(yt, pb)
        d_rmse.append(mb["rmse"] - ma["rmse"])
        d_mae.append(mb["mae"] - ma["mae"])
        d_r2.append(mb["r2"] - ma["r2"])

    def ci(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan"), float("nan")
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    return {"delta_rmse": ci(d_rmse), "delta_mae": ci(d_mae), "delta_r2": ci(d_r2)}


def paired_permutation_pvalue(diff: np.ndarray, *, n_perm: int, seed: int) -> float:
    if diff.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = float(np.mean(diff))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.size))
    perm = (signs * diff.reshape(1, -1)).mean(axis=1)
    return float((np.abs(perm) >= abs(obs)).mean())
