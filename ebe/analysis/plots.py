"""Figures for the paper (matplotlib, PDF + PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ebe.config import RID_ORDER  # noqa: E402

PALETTE = {"A": "#7f7f7f", "B": "#d62728", "C": "#1f77b4", "C-CF": "#9ecae1", "C-NEAR": "#6baed6",
           "C-EFF": "#08519c", "C-TS": "#3182bd", "S": "#2ca02c", "N": "#bcbd22"}


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def reliability_plot(W: pd.DataFrame, out: Path, n_bins: int = 10):
    """Assurer's predicted probability vs. simulated satisfaction rate of the LLM plans."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
    bins = np.linspace(0, 1, n_bins + 1)
    for ax, rid in zip(axes, RID_ORDER):
        p, y = W.get(f"p_{rid}"), W.get(f"A_sr_{rid}")
        if p is None or y is None:
            continue
        m = p.notna() & y.notna()
        p, y = p[m].to_numpy(), y[m].to_numpy()
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        xs, ys, ns = [], [], []
        for b in range(n_bins):
            k = idx == b
            if k.sum() >= 3:
                xs.append(p[k].mean()); ys.append(y[k].mean()); ns.append(k.sum())
        ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=0.8)
        ax.scatter(xs, ys, s=[10 + 2 * n for n in ns], c="#1f77b4", alpha=0.8)
        ax.plot(xs, ys, c="#1f77b4", lw=1)
        ax.set_title(rid)
        ax.set_xlabel("predicted p (Assurer)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("simulated satisfaction")
    _save(fig, out, "fig_calibration")


def risk_margin_plot(tab: pd.DataFrame, out: Path):
    if tab is None or tab.empty:
        return
    fig, ax = plt.subplots(figsize=(4, 2.8))
    ax.bar(tab["bin"].astype(str), tab["failure_rate"], color="#1f77b4")
    for i, (fr, n) in enumerate(zip(tab["failure_rate"], tab["n"])):
        ax.text(i, fr + 0.01, f"n={n}", ha="center", fontsize=8)
    ax.set_xlabel("risk margin of accepted plans")
    ax.set_ylabel("simulated failure rate")
    _save(fig, out, "fig_risk_margin")


def tradeoff_plot(main: pd.DataFrame, out: Path, stratum: str = "feasible"):
    d = main[main.stratum == stratum]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for _, r in d.iterrows():
        c = PALETTE.get(r.variant, "#444444")
        ax.errorbar(r.qd_mean, r.sr_mean, yerr=[[r.sr_mean - r.sr_lo], [r.sr_hi - r.sr_mean]], fmt="o", c=c)
        ax.annotate(r.variant, (r.qd_mean, r.sr_mean), textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.set_xlabel("quality distance to ideal (lower = better mission performance)")
    ax.set_ylabel("simulated success rate (all R1-R4)")
    ax.set_title(f"{stratum} situations")
    _save(fig, out, f"fig_tradeoff_{stratum}")
