"""Evaluation metrics, all computed in original units (µg/m³) on observed targets only."""
import numpy as np


def _safe(fn, *a):
    try:
        v = fn(*a)
        return float(v) if np.isfinite(v) else None
    except (ValueError, ZeroDivisionError):
        return None


def compute_metrics(y_true, y_pred, lo=None, hi=None, report_horizons=(6, 12, 24),
                    smog_thr=150, extreme_thr=250):
    """y_true, y_pred: (N, H) arrays; y_true NaN where unobserved.
    lo/hi: optional (N, H) prediction interval bounds."""
    out = {}
    valid_all = ~np.isnan(y_true)
    err_all = np.abs(y_pred - y_true)[valid_all]
    out["all"] = {"mae": float(err_all.mean()), "rmse": float(np.sqrt((err_all ** 2).mean())),
                  "n": int(valid_all.sum())}
    for h in report_horizons:
        yt, yp = y_true[:, h - 1], y_pred[:, h - 1]
        v = ~np.isnan(yt)
        yt, yp = yt[v], yp[v]
        e = yp - yt
        d = {"n": int(v.sum()), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
             "bias": float(e.mean())}
        smog = yt >= smog_thr
        d["mae_smog"] = float(np.abs(e[smog]).mean()) if smog.any() else None
        d["mae_clean"] = float(np.abs(e[~smog]).mean()) if (~smog).any() else None
        # Extreme-event detection: does the forecast cross the hazardous threshold when the truth does?
        true_ext, pred_ext = yt >= extreme_thr, yp >= extreme_thr
        tp = int((true_ext & pred_ext).sum())
        d["n_extreme"] = int(true_ext.sum())
        d["extreme_recall"] = tp / true_ext.sum() if true_ext.any() else None
        d["extreme_precision"] = tp / pred_ext.sum() if pred_ext.any() else None
        d["false_alarm_rate"] = (float((~true_ext & pred_ext).sum() / (~true_ext).sum())
                                 if (~true_ext).any() else None)
        if lo is not None and hi is not None:
            l, u = lo[:, h - 1][v], hi[:, h - 1][v]
            d["interval_coverage"] = float(((yt >= l) & (yt <= u)).mean())
            d["interval_width"] = float((u - l).mean())
        out[f"h{h}"] = {k: (float(x) if isinstance(x, (np.floating, float)) else x) for k, x in d.items()}
    return out
