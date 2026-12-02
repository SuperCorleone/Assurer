"""The Assurer's five steps (Framework of our proposed approach), as small functions.

Step 1  predict adaptation consequences   quality_profile(), consequences()
Step 2  generate explanations             consequences() -> change attribution (baseline Shapley
                                          over the 4 CFs, current -> proposed) + global SHAP
                                          (explain.ExactShapley, used by artifact.Assurer)
Step 3  explore counterfactual alternatives  counterfactual.PlanCounterfactual
                                          (rules nearest / toward_safe / efficient)
Step 4  assess runtime constraints        check_constraints(), OperationalConstraints
Step 5  select an adaptation              artifact.Assurer.assess (ACCEPT / REPAIR / FALLBACK)

Quality attributes. Requirement satisfaction R1-R4 (perception: R1 obstacle classification;
safety: R2 protective distance, R3 no contact, R4 no collision) is *predicted* by the
requirement models. The benchmark has no energy or mission-time measurements, so mission
efficiency is described by two documented *proxies* computed from the configuration itself,
consistent with the benchmark's ideal point [100, 0, 0, 0] and with the planner's
documentation: "mission speed" = cruise speed / 100 (higher is better) and "energy use" =
mean of image resolution, illuminance and controls responsiveness / 100 (lower is better).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

from ebe.assurer.explain import baseline_shapley
from ebe.config import (CF, CF_KEYS, EFFICIENCY_ATTRIBUTES, KEY2NAME, NAME2KEY, OF,
                        QUALITY_ATTRIBUTES, RID2IDX, RID_ORDER, RIDS)
from ebe.data import quality_distance

MISSION_SPEED, ENERGY_USE = EFFICIENCY_ATTRIBUTES
ATTRIBUTES = QUALITY_ATTRIBUTES                         # what the planner may make claims about
# which CF drives which efficiency proxy, and the sign of "worse" when the CF increases
_EFF_DRIVER = {MISSION_SPEED: ({0}, -1), ENERGY_USE: ({1, 2, 3}, +1)}


# ---------------------------------------------------------------- step 1
def efficiency_profile(cf: Sequence[float]) -> dict:
    cf = [float(v) for v in cf]
    return {MISSION_SPEED: round(cf[0] / 100.0, 4),
            ENERGY_USE: round(float(np.mean(cf[1:])) / 100.0, 4),
            "quality distance": round(quality_distance(cf), 4)}


def quality_profile(cf: Sequence[float], p: Sequence[float]) -> dict:
    """Predicted requirement probabilities (R1..R4) + efficiency proxies of one configuration."""
    return {**{rid: round(float(p[RID2IDX[rid]]), 4) for rid in RID_ORDER}, **efficiency_profile(cf)}


def efficiency_effect(attribute: str, j: int, change: str) -> str:
    """Effect of changing CF j (increase/decrease/keep) on an efficiency proxy: improve/worsen/none,
    or 'n/a' if the proxy does not depend on that CF."""
    drivers, worse_sign = _EFF_DRIVER[attribute]
    if j not in drivers:
        return "n/a"
    if change == "keep":
        return "none"
    s = 1 if change == "increase" else -1
    return "worsen" if s == worse_sign else "improve"


def change_direction(a: float, b: float, tol: float = 0.5) -> str:
    return "increase" if b - a > tol else ("decrease" if b - a < -tol else "keep")


def consequences(predict: Callable, cf_current: Sequence[float], cf_plan: Sequence[float],
                 of: Sequence[float], eps: float = 0.02) -> dict:
    """Steps 1+2: expected consequences of the adaptation current -> plan, attributed to each
    changed parameter (exact Shapley over the 4 CFs, 16 model evaluations). A requirement effect
    is 'undesirable' when the parameter's contribution is below -eps (probability units)."""
    x = list(map(float, cf_plan)) + list(map(float, of))
    phi, p_cur, p_plan = baseline_shapley(predict, x, list(map(float, cf_current)) + list(map(float, of)))
    changes = []
    for j, (key, name) in enumerate(zip(CF_KEYS, CF)):
        a, b = float(cf_current[j]), float(cf_plan[j])
        ch = change_direction(a, b)
        if ch == "keep":
            continue
        eff = {rid: round(float(phi[RID2IDX[rid], j]), 4) for rid in RID_ORDER}
        und = [rid for rid in RID_ORDER if eff[rid] < -eps]
        effic = {att: efficiency_effect(att, j, ch) for att in EFFICIENCY_ATTRIBUTES}
        und += [att for att, e in effic.items() if e == "worsen"]
        changes.append({"feature": key, "name": name, "from": a, "to": b, "change": ch,
                        "requirement_effects": eff,
                        "efficiency_effects": {k: v for k, v in effic.items() if v != "n/a"},
                        "undesirable": und})
    return {
        "p_current": {rid: round(float(p_cur[RID2IDX[rid]]), 4) for rid in RID_ORDER},
        "p_plan": {rid: round(float(p_plan[RID2IDX[rid]]), 4) for rid in RID_ORDER},
        "delta_p": {rid: round(float(p_plan[RID2IDX[rid]] - p_cur[RID2IDX[rid]]), 4) for rid in RID_ORDER},
        "quality_current": quality_profile(cf_current, p_cur),
        "quality_plan": quality_profile(cf_plan, p_plan),
        "attribution": {rid: {key: round(float(phi[RID2IDX[rid], j]), 4) for j, key in enumerate(CF_KEYS)}
                        for rid in RID_ORDER},
        "changes": changes,
        "eps": eps,
    }


# ---------------------------------------------------------------- step 4
class OperationalConstraints:
    """Optional, configurable operational bounds on the configuration, possibly conditional on the
    environment, e.g. (YAML)
        - {name: "low battery", when: {power: [0, 30]}, bounds: {illuminance: [0, 60]}}
    Keys are snake_case (cruise_speed, power, ...) or dataset names. Not used in the main
    experiment unless configured: the simulator does not evaluate them."""

    def __init__(self, rules: Iterable[dict] | None = None):
        self.rules = []
        for r in rules or []:
            when = {self._of_idx(k): tuple(map(float, v)) for k, v in (r.get("when") or {}).items()}
            bounds = {self._cf_idx(k): tuple(map(float, v)) for k, v in (r.get("bounds") or {}).items()}
            self.rules.append({"name": r.get("name") or "operational", "when": when, "bounds": bounds})

    @staticmethod
    def _cf_idx(k: str) -> int:
        return CF.index(KEY2NAME.get(k, k))

    @staticmethod
    def _of_idx(k: str) -> int:
        return OF.index(KEY2NAME.get(k, k))

    def __bool__(self) -> bool:
        return bool(self.rules)

    def active(self, of: Sequence[float]) -> list[dict]:
        return [r for r in self.rules if all(lo <= float(of[i]) <= hi for i, (lo, hi) in r["when"].items())]

    def mask(self, C: np.ndarray, of: Sequence[float]) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, float))
        ok = np.ones(len(C), dtype=bool)
        for r in self.active(of):
            for j, (lo, hi) in r["bounds"].items():
                ok &= (C[:, j] >= lo - 1e-9) & (C[:, j] <= hi + 1e-9)
        return ok

    def checks(self, cf: Sequence[float], of: Sequence[float]) -> list[dict]:
        out = []
        for r in self.active(of):
            for j, (lo, hi) in r["bounds"].items():
                v = float(cf[j])
                out.append({"constraint": f"{r['name']}: {NAME2KEY[CF[j]]} in [{lo:g}, {hi:g}]",
                            "kind": "operational", "value": v, "ok": bool(lo - 1e-9 <= v <= hi + 1e-9)})
        return out


def check_constraints(cf: Sequence[float], of: Sequence[float], p: Sequence[float], tau: float,
                      rho: float | None = None, risk: dict | None = None,
                      operational: OperationalConstraints | None = None) -> dict:
    """Step 4: check one configuration (proposed or alternative) against the runtime constraints:
    every requirement expected with probability >= tau; optionally a risk margin >= rho and
    configured operational bounds."""
    checks = [{"constraint": f"P({rid}) >= {tau:g}", "kind": "requirement",
               "value": round(float(p[RID2IDX[rid]]), 4), "ok": bool(p[RID2IDX[rid]] >= tau)}
              for rid in RID_ORDER]
    if rho is not None:
        m = None if risk is None else risk.get("margin")
        checks.append({"constraint": f"risk margin >= {rho:g}", "kind": "risk",
                       "value": m, "ok": bool(m is not None and m >= rho)})
    if operational:
        checks += operational.checks(cf, of)
    return {"ok": all(c["ok"] for c in checks), "checks": checks,
            "failed": [c["constraint"] for c in checks if not c["ok"]]}


# ---------------------------------------------------------------- planner claims (reporting only)
def claim_attribute(c: dict) -> str | None:
    """Planner claims name the affected quality in 'attribute' (new schema) or 'requirement' (pilot)."""
    return c.get("attribute") or c.get("requirement")


def side_effect_check(cons: dict | None, claims: list[dict] | None) -> dict | None:
    """Which undesirable consequences of the plan (Step 2) did the planner itself acknowledge
    (a claim with the same feature and attribute and effect 'worsen')? Reporting only."""
    if not cons:
        return None
    said = {(c.get("feature"), claim_attribute(c)) for c in claims or [] if c.get("effect") == "worsen"}
    und, ack, unack = [], [], []
    for ch in cons["changes"]:
        for att in ch["undesirable"]:
            item = {"feature": ch["feature"], "attribute": att, "change": ch["change"],
                    "effect": ch["requirement_effects"].get(att)}
            und.append(item)
            (ack if (ch["feature"], att) in said else unack).append(item)
    req = [u for u in und if u["attribute"] in RIDS]
    return {"n_undesirable": len(und), "n_acknowledged": len(ack), "unacknowledged": unack,
            "n_undesirable_requirements": len(req),
            "n_unacknowledged_requirements": sum(u["attribute"] in RIDS for u in unack)}
