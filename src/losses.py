"""Masked losses. `m` is 1 where the target hour was actually observed, so
missing targets contribute nothing (we never train on invented values).

- MSE: penalises squared error; dominated by large errors and sensitive to outliers.
- Huber: quadratic for |e| < delta, linear beyond; robust to occasional sensor spikes.
- Quantile (pinball): for quantile q, loss = max(q*e, (q-1)*e) with e = y - y_hat.
  Minimised by the q-th conditional quantile, so q=0.1/0.5/0.9 gives a median
  forecast plus an 80% prediction interval. The median is robust like MAE.
"""
import torch
import torch.nn.functional as F


def masked_loss(pred, y, m, kind, quantiles=None, delta=1.0):
    if kind == "quantile":
        q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype).view(1, 1, -1)
        e = y.unsqueeze(-1) - pred
        loss = torch.maximum(q * e, (q - 1) * e).mean(dim=-1)
    elif kind == "mse":
        loss = (pred[..., 0] - y) ** 2
    elif kind == "huber":
        loss = F.huber_loss(pred[..., 0], y, reduction="none", delta=delta)
    else:
        raise ValueError(kind)
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def n_outputs(kind, quantiles):
    return len(quantiles) if kind == "quantile" else 1
