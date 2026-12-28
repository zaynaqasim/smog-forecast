"""Shared prediction logic used by training, evaluation and the dashboard,
so all of them produce forecasts in exactly the same way."""
import numpy as np
import pandas as pd
import torch

from .data import build_features, last_observed_pm25


def corrupt_pm25(df: pd.DataFrame, rate: float, split: str = "test", seed: int = 1234) -> pd.Series:
    """Randomly delete a fraction of observed PM2.5 values inside `split`.
    Fixed seed => identical corruption for every experiment (fair comparison)."""
    pm = df["pm25"].copy()
    if rate <= 0:
        return pm
    rng = np.random.default_rng(seed)
    cand = np.where((df["split"].values == split) & pm.notna().values)[0]
    drop = rng.choice(cand, size=int(rate * len(cand)), replace=False)
    pm.iloc[drop] = np.nan
    return pm


def ridge_design(X, idx, lags=24):
    """Flattened last `lags` hours of features for linear baseline."""
    offs = np.arange(-lags + 1, 1)
    return X[idx[:, None] + offs[None, :]].reshape(len(idx), -1)


@torch.no_grad()
def predict_neural(model, X, idx, lookback, device, batch=1024):
    model.eval()
    Xt = torch.from_numpy(X)
    outs = []
    for s in range(0, len(idx), batch):
        b = idx[s: s + batch]
        xb = torch.stack([Xt[t - lookback + 1: t + 1] for t in b]).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0,))


def unscale_outputs(raw, stats, loss_kind, quantiles, log_target=False):
    """raw (N, H, Q) standardized -> point, lo, hi in µg/m³ (clipped at 0).
    With log_target the model works in log(1+PM2.5); exp is monotonic, so
    quantiles in log space map directly to quantiles in µg/m³."""
    mu, sd = stats["pm25_log" if log_target else "pm25"]
    v = raw * sd + mu
    if log_target:
        v = np.expm1(np.clip(v, None, 8.0))   # cap at ~3000 µg/m³ to avoid overflow
    if loss_kind == "quantile":
        v = np.sort(v, axis=-1)                       # prevent quantile crossing
        mid = int(np.argmin(np.abs(np.array(quantiles) - 0.5)))
        point, lo, hi = v[..., mid], v[..., 0], v[..., -1]
        return np.clip(point, 0, None), np.clip(lo, 0, None), np.clip(hi, 0, None)
    return np.clip(v[..., 0], 0, None), None, None


def forecast(exp, artefact, df, stats, idx, cfg, device="cpu", pm25_override=None):
    """Return (point, lo, hi) arrays of shape (N, H) in µg/m³ for issue indices idx."""
    H, L = cfg["window"]["horizon"], cfg["window"]["lookback"]
    if exp["type"] == "persistence":
        last = last_observed_pm25(df, pm25_override)[idx]
        return np.repeat(last[:, None], H, axis=1), None, None
    log = exp.get("log_target", False)
    X, _ = build_features(df, stats, exp.get("use_weather", True), exp.get("use_mask", True),
                          pm25_override, log_target=log, trend=exp.get("trend", False))
    if exp["type"] == "ridge":
        Z = ridge_design(X, idx)
        raw = np.stack([m.predict(Z) for m in artefact], axis=1)[..., None]
        p, _, _ = unscale_outputs(raw, stats, "mse", None, log)
        return p, None, None
    raw = predict_neural(artefact, X, idx, L, device)
    return unscale_outputs(raw, stats, exp["loss"], cfg["training"]["quantiles"], log)
