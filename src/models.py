"""Forecasting models. All neural models map (B, L, F) -> (B, H, Q)
where H = horizon (24) and Q = number of outputs per hour
(1 for point losses, len(quantiles) for quantile loss)."""
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Recurrent encoder; the last hidden state summarises the 72 h history and a
    small MLP head emits all 24 horizons at once (direct multi-horizon forecasting,
    which avoids error accumulation from recursive one-step forecasting)."""

    def __init__(self, n_features, horizon, n_out, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.H, self.Q = horizon, n_out
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, horizon * n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).view(-1, self.H, self.Q)


class TransformerForecaster(nn.Module):
    """Temporal Transformer encoder. Self-attention lets every hour in the window
    attend directly to any other hour (e.g. same hour yesterday, the start of a
    stagnation episode) instead of passing information step by step as in an LSTM.
    Learnable positional embeddings encode the position within the 72 h window."""

    def __init__(self, n_features, horizon, n_out, lookback, d_model=64, nhead=4, layers=2, dropout=0.1):
        super().__init__()
        self.H, self.Q = horizon, n_out
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, lookback, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, dropout,
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # head sees the last time step (most recent state) + mean pooled context
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model, horizon * n_out))

    def forward(self, x):
        h = self.proj(x) + self.pos[:, : x.size(1)]
        h = self.norm(self.encoder(h))
        z = torch.cat([h[:, -1], h.mean(dim=1)], dim=-1)
        return self.head(z).view(-1, self.H, self.Q)


def build_model(arch, n_features, cfg, n_out):
    H, L = cfg["window"]["horizon"], cfg["window"]["lookback"]
    if arch == "lstm":
        return LSTMForecaster(n_features, H, n_out, **cfg["model"]["lstm"])
    if arch == "transformer":
        return TransformerForecaster(n_features, H, n_out, L, **cfg["model"]["transformer"])
    raise ValueError(arch)
