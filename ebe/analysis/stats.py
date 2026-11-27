"""Statistics used in the paper (paired design; cf. XDA-II/GLASS):
McNemar (binary outcomes), Wilcoxon signed-rank (continuous), situation-clustered
bootstrap CIs, Vargha-Delaney A12 effect size, Holm correction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def cluster_bootstrap_ci(df: pd.DataFrame, value: str, cluster: str = "situation_id", stat=np.mean,
                         n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    d = df[[cluster, value]].dropna()
    if d.empty:
        return (np.nan, np.nan, np.nan)
    groups = [g[value].to_numpy() for _, g in d.groupby(cluster)]
    rng = np.random.default_rng(seed)
    est = float(stat(d[value].to_numpy()))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        boots[b] = stat(np.concatenate([groups[i] for i in idx]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def vd_a12(x, y) -> float:
    """P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return float(gt + 0.5 * eq)


def paired_wilcoxon(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    d = x[m] - y[m]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(x[m], y[m], zero_method="wilcox").pvalue)


def paired_mcnemar(a, b) -> tuple[float, dict]:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    t = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    if t[0][1] + t[1][0] == 0:
        return 1.0, {"table": t}
    return float(mcnemar(t, exact=True).pvalue), {"table": t}


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    m = np.isfinite(p)
    if m.any():
        out[m] = multipletests(p[m], method="holm")[1]
    return out.tolist()
