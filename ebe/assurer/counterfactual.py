"""M5 / Framework step 3: counterfactual alternatives over the Assurer's requirement models.

Plan counterfactuals (REPAIR) -- three rules for "an alternative configuration":
* nearest:     the configuration closest to the LLM plan (normalised L1 over the 4 CFs)
               whose predicted probabilities all reach tau. Exhaustive search over a coarse
               CF grid (11^4 = 14,641 points at step 10, one vectorised prediction), then a
               finer local grid around the best point. Ties broken by quality distance.
* toward_safe: walk the straight line from the plan to the safe mode and stop at the
               first point whose predicted probabilities all reach tau (keeps the plan's
               direction, gives up mission quality only as far as needed).
* efficient:   the grid configuration with the best mission quality (smallest quality
               distance to the ideal point) whose predicted probabilities all reach tau,
               regardless of the plan (what a model-based optimiser would pick).

Environment counterfactual (risk): for the configuration that would be executed, the
smallest single-variable change of the environment (OF) that makes some requirement drop
below tau. Its normalised size is the *risk margin*.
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
        self._cache: tuple | None = None              # (OF, grid predictions) of the last call

    def grid_P(self, of: Sequence[float]) -> np.ndarray:
        """Predictions on the whole CF grid for one environment (cached for repeated calls)."""
        key = tuple(np.round(np.asarray(of, float), 6))
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, self._eval(self.grid, of))
        return self._cache[1]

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
        P = self.grid_P(of)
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
        P = self.grid_P(of)
        n_eval = len(self.grid)
        if self.robust:
            rob = self._robust(P.min(1) >= tau)
            extra = (lambda C, PP, _r=rob: _r) if extra_ok is None else (lambda C, PP, _r=rob: _r & extra_ok(C, PP))
        else:
            extra = extra_ok
        best = self._pick(self.grid, P, cf_plan, tau, extra)
        if best is None:
            j = int(np.argmax(P.min(1)))
            return {"found": False, "rule": "nearest", "n_evaluated": n_eval,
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
        return {"found": True, "rule": "nearest", "cf": [float(v) for v in cf], "l1_distance": round(d, 4),
                "p_after": dict(zip(RIDS, np.round(p, 4).tolist())), "min_p_after": float(p.min()),
                "n_evaluated": n_eval}

    def toward(self, of: Sequence[float], cf_plan: Sequence[float], target_cf: Sequence[float], tau: float,
               step: float = 0.05, mask_ok: Callable | None = None, point_ok: Callable | None = None) -> dict:
        """Rule toward_safe: first point on the segment plan -> target_cf (alpha = step, 2*step, ..., 1)
        whose predictions all reach tau. mask_ok(C) -> bool array (vectorised extra condition),
        point_ok(cf) -> bool (expensive extra condition, checked in order)."""
        plan, target = np.asarray(cf_plan, float), np.asarray(target_cf, float)
        alphas = np.round(np.arange(step, 1.0 + _EPS, step), 6)
        C = np.round((1 - alphas)[:, None] * plan[None, :] + alphas[:, None] * target[None, :], 2)
        P = self._eval(C, of)
        ok = P.min(1) >= tau
        if mask_ok is not None:
            ok &= mask_ok(C)
        for k in np.where(ok)[0]:
            if point_ok is None or point_ok(C[k].tolist()):
                return {"found": True, "rule": "toward_safe", "cf": [float(v) for v in C[k]],
                        "alpha": float(alphas[k]),
                        "l1_distance": round(float(np.abs(C[k] - plan).sum() / (100.0 * len(CF))), 4),
                        "p_after": dict(zip(RIDS, np.round(P[k], 4).tolist())), "min_p_after": float(P[k].min()),
                        "n_evaluated": len(C)}
        j = int(np.argmax(P.min(1)))
        return {"found": False, "rule": "toward_safe", "n_evaluated": len(C),
                "best_min_p": float(P.min(1)[j]), "best_cf": C[j].tolist(), "best_alpha": float(alphas[j])}

    def most_efficient(self, of: Sequence[float], tau: float, mask_ok: Callable | None = None,
                       point_ok: Callable | None = None, max_checks: int = 60,
                       cf_plan: Sequence[float] | None = None) -> dict:
        """Rule efficient: grid configuration with the smallest quality distance whose predictions
        all reach tau (ties: higher lowest probability)."""
        P = self.grid_P(of)
        ok = P.min(1) >= tau
        if self.robust:
            ok = self._robust(ok)
        if mask_ok is not None:
            ok &= mask_ok(self.grid)
        idx = np.where(ok)[0]
        order = idx[np.lexsort((-P[idx].min(1), _qd(self.grid[idx])))]
        for k in order[:max_checks if point_ok is not None else 1]:
            c = self.grid[k]
            if point_ok is None or point_ok(c.tolist()):
                out = {"found": True, "rule": "efficient", "cf": [float(v) for v in c],
                       "p_after": dict(zip(RIDS, np.round(P[k], 4).tolist())), "min_p_after": float(P[k].min()),
                       "n_evaluated": len(self.grid)}
                if cf_plan is not None:
                    out["l1_distance"] = round(float(np.abs(c - np.asarray(cf_plan, float)).sum()
                                                     / (100.0 * len(CF))), 4)
                return out
        j = int(np.argmax(P.min(1)))
        return {"found": False, "rule": "efficient", "n_evaluated": len(self.grid),
                "best_min_p": float(P.min(1)[j]), "best_cf": self.grid[j].tolist()}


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
