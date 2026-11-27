"""M6: the Assurer -- assurance artifact + decision (ACCEPT / REPAIR / FALLBACK).

Independence by construction (advisor's point 2): ``Assurer.assess`` receives only
numbers (environment OF and the planned CF). The LLM's rationale and claimed
effects are *not* inputs to the decision; they are compared against the models
afterwards in ``Assurer.rationale_check`` purely for reporting.

Wording (advisor's point 1): the artifact states what the plan is *expected* to do
and with what *confidence*; it never claims that a plan is verified or correct.

Decision enum borrows AgentSpec's EnforceResult: ACCEPT~CONTINUE,
REPAIR~invoke corrective action, FALLBACK~STOP (switch to safe mode).
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ebe.assurer.counterfactual import PlanCounterfactual, risk_margin
from ebe.assurer.explain import ExactShapley, attribution_summary
from ebe.config import CF, CF_KEYS, FEATURES, OF, RIDS, RID2IDX
from ebe.data import quality_distance

ACCEPT, REPAIR, FALLBACK = "ACCEPT", "REPAIR", "FALLBACK"
EFFECT_EPS = 0.01


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


class Assurer:
    def __init__(self, models, background: np.ndarray, fallback_cf: Sequence[float], tau: float = 0.8,
                 top_k: int = 3, grid_step: float = 10, refine_step: float = 2, risk_step: float = 1.0,
                 repair_margin: float = 0.0, robust_repair: bool = False, repair_models=None):
        self.models = models
        self.predict = models.predict_proba
        self.background = np.asarray(background, float)
        self.shap = ExactShapley(self.predict, self.background)
        # REPAIR may search with a different (e.g. pessimistic ensemble) predictor
        self.repair_predict = repair_models.predict_proba if repair_models is not None else self.predict
        self.pcf = PlanCounterfactual(self.repair_predict, grid_step, refine_step, robust=robust_repair)
        self.repair_margin = float(repair_margin)   # REPAIR targets p >= tau + repair_margin
        self.fallback_cf = [float(v) for v in fallback_cf]
        self.tau = tau
        self.top_k = top_k
        self.risk_step = risk_step

    # ------------------------------------------------------------ core
    def assess(self, of: Sequence[float], cf_plan: Sequence[float], *, tau: float | None = None,
               repair: bool = True, rho: float | None = None, explain: bool = True,
               risk: bool = True, repair_margin: float | None = None, pcf=None) -> dict:
        """Build the assurance artifact and decide. Inputs are numbers only.
        repair_margin / pcf override the defaults (used for offline ablation variants)."""
        tau = self.tau if tau is None else tau
        pcf = self.pcf if pcf is None else pcf
        repair_margin = self.repair_margin if repair_margin is None else repair_margin
        of, cf_plan = [float(v) for v in of], [float(v) for v in cf_plan]
        x = cf_plan + of
        timing: dict[str, float] = {}
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        p = self.predict(np.asarray(x)[None, :])[0]
        timing["predict"] = _ms(t0)

        attribution = None
        if explain:
            t0 = time.perf_counter()
            phi, _ = self.shap.values(x)
            attribution = attribution_summary(phi, self.top_k)
            timing["shap"] = _ms(t0)

        risk_plan = None
        if risk or rho is not None:
            t0 = time.perf_counter()
            risk_plan = risk_margin(self.predict, cf_plan, of, tau, self.risk_step)
            timing["risk_cf_plan"] = _ms(t0)

        meets_tau = bool(p.min() >= tau)
        meets_rho = rho is None or (risk_plan is not None and risk_plan["margin"] >= rho)
        plan_cf = None
        if meets_tau and meets_rho:
            decision, executed = ACCEPT, cf_plan
        elif repair:
            t0 = time.perf_counter()
            t_rep = tau + repair_margin
            plan_cf = (pcf.search(of, cf_plan, t_rep) if rho is None
                       else self._search_with_margin(of, cf_plan, t_rep, rho, pcf))
            timing["plan_cf"] = _ms(t0)
            if plan_cf["found"]:
                decision, executed = REPAIR, plan_cf["cf"]
            else:
                decision, executed = FALLBACK, self.fallback_cf
        else:
            decision, executed = FALLBACK, self.fallback_cf

        risk_exec = risk_plan
        if risk and executed != cf_plan:
            t0 = time.perf_counter()
            risk_exec = risk_margin(self.predict, executed, of, tau, self.risk_step)
            timing["risk_cf_executed"] = _ms(t0)
        p_exec = p if executed == cf_plan else self.predict(np.asarray(executed + of)[None, :])[0]
        timing["total"] = _ms(t_all)

        art = {
            "situation": dict(zip(OF, of)),
            "plan": dict(zip(CF, cf_plan)),
            "tau": tau,
            "rho": rho,
            "expected_satisfaction": {rid: {"p": round(float(p[i]), 4), "margin": round(float(p[i] - tau), 4)}
                                      for i, rid in enumerate(RIDS)},
            "min_p": round(float(p.min()), 4),
            "attribution": attribution,
            "risk_counterfactual_plan": risk_plan,
            "plan_counterfactual": plan_cf,
            "decision": decision,
            "executed_cf": dict(zip(CF, executed)),
            "executed_cf_list": executed,
            "p_executed": {rid: round(float(p_exec[i]), 4) for i, rid in enumerate(RIDS)},
            "risk_counterfactual_executed": risk_exec,
            "qd_plan": round(quality_distance(cf_plan), 4),
            "qd_executed": round(quality_distance(executed), 4),
            "timing_ms": timing,
        }
        art["statement"] = self.statement(art)
        return art

    def _search_with_margin(self, of, cf_plan, tau, rho, pcf=None, max_checks: int = 60) -> dict:
        """Variant C+R repair: nearest coarse-grid configuration that meets tau AND has risk
        margin >= rho. Candidates are checked in order of distance (at most max_checks)."""
        C, P, d, info = (pcf or self.pcf).ranked(of, cf_plan, tau)
        for k in range(min(len(C), max_checks)):
            if risk_margin(self.predict, C[k].tolist(), of, tau, self.risk_step)["margin"] >= rho:
                return {"found": True, "cf": [float(v) for v in C[k]], "l1_distance": round(float(d[k]), 4),
                        "p_after": dict(zip(RIDS, np.round(P[k], 4).tolist())),
                        "min_p_after": float(P[k].min()), "n_checked": k + 1}
        return {"found": False, "n_checked": int(min(len(C), max_checks)), "n_meeting_tau": int(len(C)), **info}

    # ------------------------------------------------------------ variants (offline, no extra LLM cost)
    def set_ensemble(self, ensemble, grid_step: float = 10, robust: bool = False) -> None:
        """Enable variant C-ENS: REPAIR must meet tau under every member of a model ensemble."""
        self.ens_pcf = PlanCounterfactual(ensemble.predict_proba, grid_step, 0, robust=robust)

    def decide_variants(self, of, cf_plan, base: dict, rhos=(), taus=(), repair_margins=()) -> dict:
        """Cheap re-decisions for ablations, re-using the base artifact (variant C)."""
        out = {"C": {"decision": base["decision"], "executed_cf": base["executed_cf_list"]}}
        if base["min_p"] >= base["tau"]:
            out["C-CF"] = {"decision": ACCEPT, "executed_cf": [float(v) for v in cf_plan]}
        else:
            out["C-CF"] = {"decision": FALLBACK, "executed_cf": self.fallback_cf}
        for rho in rhos:
            a = self.assess(of, cf_plan, rho=rho, explain=False, risk=False)
            out[f"C+R{rho:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        for tau in taus:
            if abs(tau - base["tau"]) < 1e-12:
                continue
            a = self.assess(of, cf_plan, tau=tau, explain=False, risk=False)
            out[f"C@tau{tau:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        for m in repair_margins:
            if base["decision"] == ACCEPT:
                out[f"C-RM{m:g}"] = out["C"]
            else:
                a = self.assess(of, cf_plan, explain=False, risk=False, repair_margin=m)
                out[f"C-RM{m:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        if getattr(self, "ens_pcf", None) is not None:
            if base["decision"] == ACCEPT:
                out["C-ENS"] = out["C"]
            else:
                a = self.assess(of, cf_plan, explain=False, risk=False, pcf=self.ens_pcf)
                out["C-ENS"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        return out

    # ------------------------------------------------------------ reporting only
    def rationale_check(self, of, cf_current, cf_plan, claims: list[dict]) -> list[dict]:
        """Compare the planner's claimed effects with the Assurer's models (not used for decisions)."""
        x_plan = np.asarray(list(cf_plan) + list(of), float)
        out = []
        for c in claims or []:
            try:
                fkey, req = c["feature"], c["requirement"]
                j = CF_KEYS.index(fkey)
                i = RID2IDX[req]
            except (KeyError, ValueError):
                out.append({"claim": c, "valid": False})
                continue
            x_rev = x_plan.copy()
            x_rev[j] = float(cf_current[j])
            P = self.predict(np.vstack([x_rev, x_plan]))
            dp = float(P[1, i] - P[0, i])
            moved = float(cf_plan[j]) - float(cf_current[j])
            actual_change = "increase" if moved > 0.5 else ("decrease" if moved < -0.5 else "keep")
            model_effect = "improve" if dp > EFFECT_EPS else ("worsen" if dp < -EFFECT_EPS else "none")
            claimed_change = c.get("change")
            out.append({"claim": c, "valid": True, "actual_change": actual_change,
                        "change_matches_plan": claimed_change == actual_change,
                        "model_delta_p": round(dp, 4), "model_effect": model_effect,
                        "consistent": (claimed_change == actual_change) and (c.get("effect") == model_effect)})
        return out

    def statement(self, art: dict) -> str:
        tau = art["tau"]
        ps = {rid: v["p"] for rid, v in art["expected_satisfaction"].items()}
        low = min(ps, key=ps.get)
        d = art["decision"]
        if d == ACCEPT:
            s = (f"Under the Assurer's requirement models the plan is expected to satisfy R1-R4 "
                 f"(lowest predicted probability {low} = {ps[low]:.2f} >= tau = {tau}). "
                 f"This expresses confidence, not a guarantee.")
        elif d == REPAIR:
            viol = ", ".join(f"{r} ({ps[r]:.2f})" for r in sorted(ps) if ps[r] < tau)
            pc = art["plan_counterfactual"]
            changes = ", ".join(f"{n} {a:.0f}->{b:.0f}" for n, a, b in
                                zip(CF, art["plan"].values(), pc["cf"]) if abs(a - b) > 1e-6)
            s = (f"The plan is expected to fall short on {viol} (tau = {tau}). The closest configuration "
                 f"expected to satisfy all requirements changes {changes} (normalised L1 distance "
                 f"{pc['l1_distance']:.2f}); its lowest predicted probability is {pc['min_p_after']:.2f}.")
        else:
            pc = art.get("plan_counterfactual") or {}
            best = pc.get("best_min_p")
            s = ("No configuration in the search space is expected to satisfy all requirements in this "
                 "environment" + (f" (best achievable lowest probability {best:.2f})" if best is not None else "")
                 + f"; switching to safe mode {[round(v) for v in art['executed_cf_list']]}.")
        r = art.get("risk_counterfactual_executed")
        if r and not r.get("already_below_tau") and r.get("weakest"):
            w = r["weakest"]
            s += (f" Main risk: {w['requirement']} would drop below tau if {w['variable']} changed from "
                  f"{w['from']:.0f} to {w['to']:.0f} (risk margin {r['margin']:.2f}).")
        if r and r.get("firm_flip_fails"):
            s += " The assessment also relies on the obstacle firmness staying as observed."
        att = art.get("attribution")
        if att and d != FALLBACK:
            a = att[low]
            s += (f" For {low}, the main configuration factors are "
                  + ", ".join(f"{n} ({v:+.2f})" for n, v in a["cf"][:2])
                  + "; the main environment factors are "
                  + ", ".join(f"{n} ({v:+.2f})" for n, v in a["of"][:2]) + ".")
        return s


def make_background(train_X: np.ndarray, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_X), size=min(size, len(train_X)), replace=False)
    return np.asarray(train_X, float)[idx]


def choose_fallback_auto(predict_fn, train_OF: np.ndarray, tau: float, grid_step: float = 20,
                         n_env: int = 300, seed: int = 0) -> dict:
    """Offline: CF maximising the mean (over training environments) model-predicted share of
    environments where all requirements reach tau; ties within 0.5 pp broken by quality distance."""
    import itertools
    rng = np.random.default_rng(seed)
    E = train_OF[rng.choice(len(train_OF), size=min(n_env, len(train_OF)), replace=False)]
    g = np.arange(0, 100 + 1e-9, grid_step)
    C = np.array(list(itertools.product(g, g, g, g)), float)
    score = np.zeros(len(C))
    for e in E:
        X = np.hstack([C, np.repeat(e[None, :], len(C), 0)])
        score += (predict_fn(X).min(1) >= tau)
    score /= len(E)
    qd = np.array([quality_distance(c) for c in C])
    best = score.max()
    cand = np.where(score >= best - 0.005)[0]
    i = cand[np.argmin(qd[cand])]
    return {"cf": C[i].tolist(), "share_ok": float(score[i]), "best_share": float(best), "n_env": len(E)}
