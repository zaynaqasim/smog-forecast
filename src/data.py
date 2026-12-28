"""Feature construction and sliding-window datasets.

Key design decisions (be ready to defend these in the viva):
- Inputs are only PAST values (PM2.5 + weather) up to the issue time t. Future
  weather from reanalysis would be leakage, because it is not available at t.
- Missing PM2.5 inputs are forward-filled. With `use_mask=True` the model also
  receives (a) a 0/1 observed indicator and (b) hours since the last real
  observation, so it can tell a stale filled value from a fresh one.
- Missing TARGETS are never filled: they are excluded from the loss and metrics.
- Standardisation uses training-split statistics only.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

WEATHER_COLS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
    "precipitation", "wind_speed_10m", "wind_u", "wind_v", "boundary_layer_height",
]


def load_dataset(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg["paths"]["processed_dir"] / "dataset.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def weather_cols(df):
    return [c for c in WEATHER_COLS if c in df.columns]


def fit_stats(df: pd.DataFrame) -> dict:
    tr = df[df["split"] == "train"]
    lg = np.log1p(tr["pm25"].clip(lower=0))
    stats = {"pm25": (float(tr["pm25"].mean()), float(tr["pm25"].std())),
             "pm25_log": (float(lg.mean()), float(lg.std()))}
    for c in weather_cols(df):
        stats[c] = (float(tr[c].mean()), float(tr[c].std() + 1e-6))
    return stats


def hours_since_observation(observed: np.ndarray, cap: int = 168) -> np.ndarray:
    out = np.zeros(len(observed), dtype=np.float32)
    last = -cap
    for i, o in enumerate(observed):
        if o:
            last = i
        out[i] = min(i - last, cap)
    return out


def build_features(df: pd.DataFrame, stats: dict, use_weather: bool, use_mask: bool,
                   pm25_override: pd.Series = None, log_target: bool = False,
                   trend: bool = False):
    """Return X (T, F) float32 and feature names.

    pm25_override: optional PM2.5 series with extra artificial gaps (robustness test).
    Only the INPUT features are built from it; targets always come from df['pm25'].
    log_target: represent PM2.5 as log(1 + PM2.5) (input and target), which compresses
    the huge range of smog values so extreme hours are less "surprising" to the model.
    """
    pm = df["pm25"] if pm25_override is None else pm25_override
    observed = pm.notna().values
    if log_target:
        mu, sd = stats["pm25_log"]
        pm_filled = np.log1p(pm.ffill().clip(lower=0)).fillna(mu)
    else:
        mu, sd = stats["pm25"]
        pm_filled = pm.ffill().fillna(mu)
    pm_scaled = (pm_filled - mu) / sd
    feats = {"pm25": pm_scaled.values}
    if trend:   # rate-of-change features (past only): help the model see smog onsets coming
        for k in (3, 6, 12, 24):
            feats[f"pm25_diff{k}"] = pm_scaled.diff(k).fillna(0.0).values
    if use_mask:
        feats["pm25_observed"] = observed.astype(np.float32)
        feats["hours_since_obs"] = np.log1p(hours_since_observation(observed)) / np.log1p(168)
    if use_weather:
        for c in weather_cols(df):
            m, s = stats[c]
            feats[c] = ((df[c].ffill().bfill() - m) / s).values
    local = df.index.tz_convert("Asia/Karachi")
    feats["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feats["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    names = list(feats)
    X = np.stack([np.asarray(feats[k], dtype=np.float32) for k in names], axis=1)
    return np.nan_to_num(X), names


def build_targets(df: pd.DataFrame, stats: dict, log_target: bool = False):
    y_raw = df["pm25"].values.astype(np.float32)          # µg/m³, NaN where missing
    if log_target:
        mu, sd = stats["pm25_log"]
        y_scaled = ((np.log1p(np.clip(y_raw, 0, None)) - mu) / sd).astype(np.float32)
    else:
        mu, sd = stats["pm25"]
        y_scaled = (y_raw - mu) / sd
    return y_raw, y_scaled


def last_observed_pm25(df: pd.DataFrame, pm25_override: pd.Series = None) -> np.ndarray:
    pm = df["pm25"] if pm25_override is None else pm25_override
    return pm.ffill().values.astype(np.float32)


def issue_indices(df: pd.DataFrame, split: str, lookback: int, horizon: int) -> np.ndarray:
    """Issue times t whose input window [t-L+1, t] and target window [t+1, t+H]
    both lie inside `split`, with at least one observed target."""
    lab = (df["split"].values == split).astype(int)
    obs = df["pm25_observed"].values
    T = len(df)
    cs = np.concatenate([[0], np.cumsum(lab)])
    co = np.concatenate([[0], np.cumsum(obs)])
    t = np.arange(lookback - 1, T - horizon)
    full = (cs[t + horizon + 1] - cs[t - lookback + 1]) == (lookback + horizon)
    has_target = (co[t + horizon + 1] - co[t + 1]) > 0
    return t[full & has_target]


class WindowDataset(Dataset):
    def __init__(self, X, y_scaled, idx, lookback, horizon):
        self.X = torch.from_numpy(X)
        y = torch.from_numpy(np.nan_to_num(y_scaled, nan=0.0))
        m = torch.from_numpy((~np.isnan(y_scaled)).astype(np.float32))
        self.y, self.m = y, m
        self.idx, self.L, self.H = idx, lookback, horizon

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = int(self.idx[i])
        x = self.X[t - self.L + 1: t + 1]
        y = self.y[t + 1: t + 1 + self.H]
        m = self.m[t + 1: t + 1 + self.H]
        return x, y, m


def target_matrix(y_raw, idx, horizon):
    """(N, H) matrix of true µg/m³ values for issue indices (NaN = missing)."""
    offs = np.arange(1, horizon + 1)
    return y_raw[idx[:, None] + offs[None, :]]
