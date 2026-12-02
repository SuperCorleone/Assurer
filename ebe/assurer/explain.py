"""M4 / Framework step 2: local explanations -- exact Shapley values in probability space.

* ExactShapley: interventional SHAP of the configuration against a background sample
  ("why is p(x) different from the average configuration?").
* baseline_shapley: Shapley values of the *adaptation*, current configuration -> plan,
  over the 4 CFs ("what does each changed parameter do to each requirement?").

With 9 features we can enumerate all 2^9 = 512 coalitions, so the Shapley values
are exact (no sampling), model-agnostic and identical to what
shap.explainers.Exact / KernelExplainer (with all coalitions) would return for the
same background set. Efficiency holds by construction:
    sum_j phi_ij = p_i(x) - E_bg[p_i].
"""
from __future__ import annotations

from math import factorial
from typing import Sequence

import numpy as np

from ebe.config import CF, FEATURES, N_CF, RIDS


class ExactShapley:
    def __init__(self, predict_fn, background: np.ndarray):
        """predict_fn: (N, d) -> (N, m) probabilities; background: (B, d)."""
        self.f = predict_fn
        self.bg = np.asarray(background, dtype=float)
        d = self.bg.shape[1]
        self.d = d
        n_masks = 1 << d
        self.masks = ((np.arange(n_masks)[:, None] >> np.arange(d)[None, :]) & 1).astype(bool)
        sizes = self.masks.sum(1)
        w = np.array([factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)])
        W = np.zeros((n_masks, d))
        for j in range(d):
            without = np.where(~self.masks[:, j])[0]
            W[without | (1 << j), j] += w[sizes[without]]
            W[without, j] -= w[sizes[without]]
        self.W = W
        self.base = self.f(self.bg).mean(0)            # E_bg[p], shape (m,)

    def values(self, x: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (phi (m, d), v_full (m,)) for one instance x."""
        x = np.asarray(x, dtype=float)
        rows = np.where(self.masks[:, None, :], x[None, None, :], self.bg[None, :, :])
        n_masks, B, d = rows.shape
        P = self.f(rows.reshape(-1, d)).reshape(n_masks, B, -1).mean(1)   # (512, m)
        phi = (self.W.T @ P).T                                             # (m, d)
        return phi, P[-1]


def attribution_summary(phi: np.ndarray, top_k: int = 3) -> dict:
    """phi (4, 9) -> per requirement: CF part, OF part, top-k of each (signed, probability units)."""
    out = {}
    for i, rid in enumerate(RIDS):
        row = phi[i]
        cf = sorted(zip(FEATURES[:N_CF], row[:N_CF]), key=lambda t: -abs(t[1]))
        of = sorted(zip(FEATURES[N_CF:], row[N_CF:]), key=lambda t: -abs(t[1]))
        out[rid] = {
            "cf_total": round(float(row[:N_CF].sum()), 4),
            "of_total": round(float(row[N_CF:].sum()), 4),
            "cf": [[n, round(float(v), 4)] for n, v in cf[:top_k]],
            "of": [[n, round(float(v), 4)] for n, v in of[:top_k]],
            "all": {n: round(float(v), 4) for n, v in zip(FEATURES, row)},
        }
    return out


def baseline_shapley(value_fn, x: Sequence[float], baseline: Sequence[float],
                     players: Sequence[int] = tuple(range(N_CF))) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Shapley values of the change from `baseline` to `x` (single-baseline Shapley).

    Only the features in `players` are switched (default: the 4 CFs, i.e. "what does this
    adaptation do"); all other features keep the values of x. With n players this needs 2^n
    evaluations (16 for the CFs). Efficiency: phi.sum(1) == v(x) - v(baseline with x's other
    features). value_fn: (N, d) -> (N, m). Returns (phi (m, n), v_baseline (m,), v_x (m,))."""
    x = np.asarray(x, dtype=float)
    b = x.copy()
    b[list(players)] = np.asarray(baseline, dtype=float)[list(players)]
    n = len(players)
    masks = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
    rows = np.repeat(b[None, :], 1 << n, axis=0)
    for k, j in enumerate(players):
        rows[masks[:, k], j] = x[j]
    V = np.asarray(value_fn(rows), dtype=float)                     # (2^n, m)
    sizes = masks.sum(1)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.zeros((V.shape[1], n))
    for k in range(n):
        without = np.where(~masks[:, k])[0]
        phi[:, k] = (w[sizes[without]][:, None] * (V[without | (1 << k)] - V[without])).sum(0)
    return phi, V[0], V[-1]


def feature_effect(predict_fn, x: Sequence[float], feature: str, new_value: float) -> np.ndarray:
    """p(x with feature := new_value) - p(x): the model's view of a single-feature change."""
    x = np.asarray(x, dtype=float)
    x2 = x.copy()
    x2[FEATURES.index(feature)] = new_value
    P = predict_fn(np.vstack([x, x2]))
    return P[1] - P[0]


__all__ = ["ExactShapley", "attribution_summary", "baseline_shapley", "feature_effect", "CF"]
