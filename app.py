"""PM2.5 forecast dashboard (prototype).

    streamlit run app.py
    streamlit run app.py -- --config configs/smoke_test.yaml

Pick a trained model and a forecast issue time. The app shows the last 72 h,
the 6/12/24 h forecasts with prediction intervals, AQI categories, and the
observed values (when available) so you can demo on unseen test-period days
or on new data appended through the observation period.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import load_config  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.losses import n_outputs  # noqa: E402
from src.models import build_model  # noqa: E402
from src.pipeline import forecast  # noqa: E402

# US EPA 24h PM2.5 breakpoints (2024 revision), used here for colour-coding hourly values
AQI = [(0, 9.0, "Good", "#00e400"), (9.1, 35.4, "Moderate", "#ffff00"),
       (35.5, 55.4, "Unhealthy for sensitive groups", "#ff7e00"), (55.5, 125.4, "Unhealthy", "#ff0000"),
       (125.5, 225.4, "Very unhealthy", "#8f3f97"), (225.5, 1e9, "Hazardous", "#7e0023")]


def aqi_cat(v):
    for lo, hi, name, col in AQI:
        if v <= hi:
            return name, col
    return AQI[-1][2], AQI[-1][3]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    a, _ = ap.parse_known_args()
    return a


class _ResidualWrapper(torch.nn.Module):
    """Same as ResidualWrapper in train.py: net output + last observed PM2.5 (feature 0)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        return out + x[:, -1, 0].reshape((-1,) + (1,) * (out.dim() - 1))


@st.cache_resource
def load_all(config_path):
    cfg = load_config(config_path)
    df = load_dataset(cfg)
    exps = {e["name"]: e for e in cfg["experiments"]}
    runs = {}
    for d in sorted((cfg["paths"]["results_dir"] / "runs").glob("*/seed*")):
        if d.parent.name in exps and ((d / "model.pt").exists() or (d / "ridge.joblib").exists()
                                      or exps[d.parent.name]["type"] == "persistence"):
            runs[f"{d.parent.name} / {d.name}"] = d
    return cfg, df, exps, runs


@st.cache_resource
def load_artefact(run_dir_str, _cfg, exp_name, _exps):
    run_dir, exp = Path(run_dir_str), _exps[exp_name]
    if exp["type"] == "persistence":
        return None, None
    if exp["type"] == "ridge":
        return joblib.load(run_dir / "ridge.joblib"), None
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    m = build_model(exp["arch"], ck["n_features"], _cfg, n_outputs(exp["loss"], _cfg["training"]["quantiles"]))
    if exp.get("residual", False):          # tail-fix models were trained with this wrapper ("net." key prefix)
        m = _ResidualWrapper(m)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["stats"]


def main():
    st.set_page_config(page_title="Lahore PM2.5 forecast", layout="wide")
    args = parse_args()
    cfg, df, exps, runs = load_all(args.config)
    from src.data import fit_stats
    train_stats = fit_stats(df)

    st.title(f"{cfg['city']} PM2.5 forecast: 6 / 12 / 24 hours ahead")
    st.caption("Research prototype for the CS 419 project. Forecasts use only data available at the issue time.")
    if not runs:
        st.error("No trained runs found. Run `python train.py` first."); return

    names = list(runs)
    default = next((i for i, n in enumerate(names) if n.startswith("imp_resid_refit")), 0)  # accuracy mode by default
    choice = st.sidebar.selectbox("Model", names, index=default)
    exp_name = choice.split(" / ")[0]
    exp = exps[exp_name]
    art, stats = load_artefact(str(runs[choice]), cfg, exp_name, exps)
    stats = stats or train_stats

    L, H = cfg["window"]["lookback"], cfg["window"]["horizon"]
    local = df.index.tz_convert(cfg["timezone_local"])
    split_pick = st.sidebar.radio("Choose issue time from", ["test", "val", "latest available"], index=0)
    if split_pick == "latest available":
        t_idx = int(np.where(df["pm25_observed"].values == 1)[0].max())
    else:
        cand = np.where(df["split"].values == split_pick)[0]
        cand = cand[(cand >= L - 1)]
        dates = sorted(set(local[cand].date))
        d = st.sidebar.date_input("Date (local)", value=dates[len(dates) // 2], min_value=dates[0], max_value=dates[-1])
        hr = st.sidebar.slider("Hour (local)", 0, 23, 8)
        target = pd.Timestamp(f"{d} {hr:02d}:00", tz=cfg["timezone_local"]).tz_convert("UTC")
        t_idx = int(df.index.get_indexer([target], method="nearest")[0])
    t_idx = max(t_idx, L - 1)

    p, lo, hi = forecast(exp, art, df, stats, np.array([t_idx]), cfg, "cpu")
    p = p[0]; lo = lo[0] if lo is not None else None; hi = hi[0] if hi is not None else None
    issue_local = local[t_idx]
    fut_idx = pd.date_range(df.index[t_idx] + pd.Timedelta(hours=1), periods=H, freq="h", tz="UTC")
    fut_local = fut_idx.tz_convert(cfg["timezone_local"])
    truth = df["pm25"].reindex(fut_idx).values

    st.subheader(f"Issued {issue_local:%a %d %b %Y, %H:%M} (local) · model `{choice}`")
    cols = st.columns(len(cfg["window"]["report_horizons"]))
    for c, h in zip(cols, cfg["window"]["report_horizons"]):
        name, col = aqi_cat(p[h - 1])
        interval = (f"<div style='font-size:0.85em;color:#444'>80% interval {lo[h-1]:.0f}–{hi[h-1]:.0f}</div>"
                    if lo is not None else "")
        obs = (f"<div style='font-size:0.85em;color:#444'>observed: {truth[h-1]:.0f}</div>"
               if not np.isnan(truth[h - 1]) else "")
        # Fixed dark text on a light card, so it stays readable in both light and dark themes
        c.markdown(
            f"<div style='border-left:8px solid {col};padding:10px 14px;background:#f6f6f6;"
            f"border-radius:6px;color:#111'>"
            f"<div style='font-weight:600;color:#111'>+{h} h ({fut_local[h-1]:%H:%M})</div>"
            f"<div style='color:#111'><span style='font-size:2em;font-weight:600'>{p[h-1]:.0f}</span> µg/m³</div>"
            f"<div style='font-weight:600;color:{col if name not in ('Moderate', 'Good') else '#111'}'>{name}</div>"
            f"{interval}{obs}</div>", unsafe_allow_html=True)

    hist = df.iloc[t_idx - L + 1: t_idx + 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index.tz_convert(cfg["timezone_local"]), y=hist["pm25"], name="observed (history)",
                             mode="lines+markers", marker=dict(size=3), line=dict(color="black")))
    if lo is not None:
        fig.add_trace(go.Scatter(x=list(fut_local) + list(fut_local[::-1]), y=list(hi) + list(lo[::-1]),
                                 fill="toself", fillcolor="rgba(228,87,86,0.2)", line=dict(width=0),
                                 name="10–90% interval"))
    fig.add_trace(go.Scatter(x=fut_local, y=p, name="forecast", line=dict(color="#e45756", width=3)))
    if not np.all(np.isnan(truth)):
        fig.add_trace(go.Scatter(x=fut_local, y=truth, name="observed (future, for evaluation)",
                                 line=dict(color="grey", dash="dot")))
    fig.add_hline(y=cfg["qc"]["extreme_threshold"], line_dash="dot", line_color="red",
                  annotation_text="extreme threshold")
    fig.add_vline(x=issue_local, line_dash="dash", line_color="grey")
    fig.update_layout(height=430, yaxis_title="PM2.5 (µg/m³)", legend=dict(orientation="h", y=-0.2),
                      margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    miss = 1 - hist["pm25_observed"].mean()
    if miss > 0:
        st.warning(f"{miss:.0%} of PM2.5 values in the last {L} h were missing and forward-filled.")
    with st.expander("Weather in the input window"):
        wc = [c for c in ["wind_speed_10m", "boundary_layer_height", "relative_humidity_2m", "temperature_2m"]
              if c in df]
        st.line_chart(hist[wc].set_index(hist.index.tz_convert(cfg["timezone_local"])))


if __name__ == "__main__":
    main()
