"""M5: counterfactuals over the Assurer's requirement models.

* plan counterfactual (REPAIR): the configuration closest to the LLM plan
  (normalised L1 over the 4 CFs) whose predicted probabilities all reach tau.
  Exhaustive search over a coarse CF grid (11^4 = 14,641 points at step 10, one
  vectorised prediction), then a finer local grid around the best point. Ties are
  broken by quality distance to the ideal point (better mission performance).
* environment counterfactual (risk): for the configuration that would be executed,
  the smallest single-variable change of the environment (OF) that makes some
  requirement drop below tau. Its normalised size is the *risk margin*.
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np

from ebe.config import CF, IDEAL_CF, OF, RIDS

_EPS = 1e-9


def _qd(C: np.ndarray) -> np.ndarray:
    d = (C - np.asarray(IDEAL_CF)) / 100.0
    return np.sqrt((d ** 2).sum(1) / C.shape[1])


def _grid(step: float) -> np.ndarray:
    g = np.arange(0.0, 100.0 + _EPS, step)
    return np.array(list(itertools.product(g, g, g, g)), dtype=float)


class PlanCounterfactual:
    """robust=True keeps only grid points whose axis-neighbours (+-1 grid step in every CF)
    also meet tau (4-D binary erosion; outside the domain counts as feasible). This avoids
    "counterfactuals" that sit on isolated, noise-induced bumps of the models."""

    def __init__(self, predict_fn: Callable, grid_step: float = 10.0, refine_step: float = 2.0,
                 robust: bool = False):
        self.f = predict_fn
        self.grid_step = grid_step
        self.refine_step = refine_step
        self.robust = robust
        self.grid = _grid(grid_step)
        self.n_axis = int(round(100.0 / grid_step)) + 1

    def _robust(self, ok: np.ndarray) -> np.ndarray:
        from scipy.ndimage import binary_erosion, generate_binary_structure
        g = self.n_axis
        struct = generate_binary_structure(4, 1)          # centre + direct neighbours
        return binary_erosion(ok.reshape(g, g, g, g), structure=struct, border_value=1).reshape(-1)

    def _eval(self, C: np.ndarray, of: Sequence[float]) -> np.ndarray:
        X = np.hstack([C, np.repeat(np.asarray(of, float)[None, :], len(C), 0)])
        return self.f(X)

    def _pick(self, C, P, cf_plan, tau, extra_ok=None):
        ok = P.min(1) >= tau
        if extra_ok is not None:
            ok &= extra_ok(C, P)
        if not ok.any():
            return None
        Cok, Pok = C[ok], P[ok]
        d = np.abs(Cok - np.asarray(cf_plan, float)).sum(1) / (100.0 * len(CF))
        order = np.lexsort((_qd(Cok), np.round(d, 9)))
        i = order[0]
        return Cok[i], Pok[i], float(d[i])

    def ranked(self, of: Sequence[float], cf_plan: Sequence[float], tau: float):
        """All coarse-grid configurations predicted to meet tau, sorted by (distance to plan, QD)."""
        P = self._eval(self.grid, of)
        ok = P.min(1) >= tau
        if self.robust:
            ok = self._robust(ok)
        C, Pk = self.grid[ok], P[ok]
        d = np.abs(C - np.asarray(cf_plan, float)).sum(1) / (100.0 * len(CF))
        order = np.lexsort((_qd(C), np.round(d, 9)))
        j = int(np.argmax(P.min(1)))
        return C[order], Pk[order], d[order], {"best_min_p": float(P.min(1)[j]), "best_cf": self.grid[j].tolist()}

    def search(self, of: Sequence[float], cf_plan: Sequence[float], tau: float,
               extra_ok: Callable | None = None) -> dict:
        P = self._eval(self.grid, of)
        n_eval = len(self.grid)
        if self.robust:
            rob = self._robust(P.min(1) >= tau)
            extra = (lambda C, PP, _r=rob: _r) if extra_ok is None else (lambda C, PP, _r=rob: _r & extra_ok(C, PP))
        else:
            extra = extra_ok
        best = self._pick(self.grid, P, cf_plan, tau, extra)
        if best is None:
            j = int(np.argmax(P.min(1)))
            return {"found": False, "n_evaluated": n_eval,
                    "best_min_p": float(P.min(1)[j]), "best_cf": self.grid[j].tolist(),
                    "best_p": dict(zip(RIDS, np.round(P[j], 4).tolist()))}
        c0 = best[0]
        if self.refine_step and self.refine_step < self.grid_step and not self.robust:
            axes = [np.clip(np.arange(c - self.grid_step, c + self.grid_step + _EPS, self.refine_step), 0, 100)
                    for c in c0]
            L = np.unique(np.array(list(itertools.product(*axes)), dtype=float), axis=0)
            PL = self._eval(L, of)
            n_eval += len(L)
            fine = self._pick(L, PL, cf_plan, tau, extra_ok)
            if fine is not None and fine[2] <= best[2]:
                best = fine
        cf, p, d = best
        return {"found": True, "cf": [float(v) for v in cf], "l1_distance": round(d, 4),
                "p_after": dict(zip(RIDS, np.round(p, 4).tolist())), "min_p_after": float(p.min()),
                "n_evaluated": n_eval}


def risk_margin(predict_fn: Callable, cf: Sequence[float], of: Sequence[float], tau: float,
                step: float = 1.0) -> dict:
    """Smallest single-OF change (normalised to [0,1]) that drops some requirement below tau."""
    x0 = np.asarray(list(cf) + list(of), dtype=float)
    rows, meta = [], []
    n_cf = len(CF)
    for j, name in enumerate(OF[:4]):                    # continuous OFs
        v0 = x0[n_cf + j]
        for direction in (-1, 1):
            deltas = np.arange(step, 100.0 + _EPS, step)
            vals = v0 + direction * deltas
            keep = (vals >= -_EPS) & (vals <= 100 + _EPS)
            for dlt, v in zip(deltas[keep], vals[keep]):
                r = x0.copy()
                r[n_cf + j] = v
                rows.append(r)
                meta.append((name, direction, float(dlt), float(v)))
    r = x0.copy()
    r[-1] = 1.0 - r[-1]
    rows.append(r)
    meta.append(("firm obstacle", 0, 1.0, float(r[-1])))
    P = predict_fn(np.vstack([x0[None, :], np.array(rows)]))
    p0, P = P[0], P[1:]
    if p0.min() < tau:
        i = int(np.argmin(p0))
        return {"margin": 0.0, "already_below_tau": True, "firm_flip_fails": None,
                "weakest": {"variable": None, "requirement": RIDS[i], "p": float(p0[i])}}
    fails = P.min(1) < tau
    first: dict[tuple, int] = {}
    for k, (name, direction, dlt, v) in enumerate(meta):
        if fails[k] and (name, direction) not in first:
            first[(name, direction)] = k
    cont = [(meta[k][2] / 100.0, k) for (name, _), k in first.items() if name != "firm obstacle"]
    flip_k = len(meta) - 1
    firm_flip_fails = bool(fails[flip_k])
    if not cont:
        out = {"margin": 1.0, "already_below_tau": False, "firm_flip_fails": firm_flip_fails, "weakest": None}
    else:
        m, k = min(cont)
        name, direction, dlt, v = meta[k]
        i = int(np.argmin(P[k]))
        out = {"margin": round(float(m), 4), "already_below_tau": False, "firm_flip_fails": firm_flip_fails,
               "weakest": {"variable": name, "from": float(x0[n_cf + OF.index(name)]), "to": v,
                           "requirement": RIDS[i], "p_at": round(float(P[k][i]), 4)}}
    out["per_variable"] = {f"{meta[k][0]}{'+' if meta[k][1] > 0 else ('-' if meta[k][1] < 0 else '')}":
                           round(meta[k][2] / 100.0, 4) for k in first.values()}
    return out
