"""M6: the Assurer -- assurance artifact + decision, following the five steps of the framework
(see framework.py): 1 predict the consequences of the proposed adaptation, 2 explain them,
3 explore counterfactual alternatives, 4 check proposed and alternative configurations against
the runtime constraints, 5 select: ACCEPT the plan, or reject it and REPAIR (execute an
alternative) or FALLBACK (safe mode).

Independence by construction (advisor's point 2): ``Assurer.assess`` receives only
numbers (environment OF, the current and the planned CF). The LLM's rationale and claimed
effects are *not* inputs to the decision; they are compared against the models afterwards
in ``Assurer.rationale_check`` / ``framework.side_effect_check`` purely for reporting.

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
from ebe.assurer.framework import (ATTRIBUTES, OperationalConstraints, change_direction,
                                   check_constraints, claim_attribute, consequences, efficiency_effect,
                                   quality_profile)
from ebe.config import CF, CF_KEYS, OF, RID_ORDER, RIDS
from ebe.data import quality_distance

ACCEPT, REPAIR, FALLBACK = "ACCEPT", "REPAIR", "FALLBACK"
RULES = ("toward_safe", "nearest", "efficient")
VARIANT_OF_RULE = {"toward_safe": "C-TS", "nearest": "C-NEAR", "efficient": "C-EFF"}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


class Assurer:
    def __init__(self, models, background: np.ndarray, fallback_cf: Sequence[float], tau: float = 0.8,
                 top_k: int = 3, grid_step: float = 10, refine_step: float = 2, risk_step: float = 1.0,
                 repair_margin: float = 0.0, robust_repair: bool = False, repair_models=None,
                 repair_rule: str = "toward_safe", rule_variants: Sequence[str] = ("nearest", "efficient"),
                 segment_step: float = 0.05, effect_eps: float = 0.02, operational=None):
        if repair_rule not in RULES or any(r not in RULES for r in rule_variants):
            raise ValueError(f"repair rules must be in {RULES}")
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
        self.repair_rule = repair_rule
        self.rule_variants = [r for r in dict.fromkeys(rule_variants) if r != repair_rule]
        self.segment_step = segment_step
        self.effect_eps = effect_eps
        self.operational = (operational if isinstance(operational, OperationalConstraints)
                            else OperationalConstraints(operational))

    # ------------------------------------------------------------ step 3: alternatives
    def _repair(self, rule: str, of, cf_plan, tau_target: float, pcf, rho=None, tau_risk=None) -> dict:
        """One counterfactual alternative by `rule` that is expected to reach tau_target (and, if
        given, has risk margin >= rho and respects the operational constraints)."""
        tau_risk = self.tau if tau_risk is None else tau_risk
        mask = (lambda C: self.operational.mask(C, of)) if self.operational else None
        point = None
        if rho is not None:
            def point(c):
                return risk_margin(self.predict, c, of, tau_risk, self.risk_step)["margin"] >= rho
        if rule == "nearest":
            if point is None:
                return pcf.search(of, cf_plan, tau_target,
                                  extra_ok=(lambda C, P: mask(C)) if mask else None)
            return self._search_with_margin(of, cf_plan, tau_target, rho, pcf, tau_risk=tau_risk, mask=mask)
        if rule == "toward_safe":
            return pcf.toward(of, cf_plan, self.fallback_cf, tau_target, self.segment_step, mask, point)
        if rule == "efficient":
            return pcf.most_efficient(of, tau_target, mask, point, cf_plan=cf_plan)
        raise ValueError(rule)

    def _alternative_entry(self, res: dict, of, cf_plan, tau, rho, risk: bool) -> dict:
        if not res.get("found"):
            return {"found": False, "best_min_p": res.get("best_min_p"), "best_cf": res.get("best_cf")}
        cf = [float(v) for v in res["cf"]]
        p = self.predict(np.asarray(cf + list(of))[None, :])[0]
        rk = risk_margin(self.predict, cf, of, tau, self.risk_step) if (risk or rho is not None) else None
        chk = check_constraints(cf, of, p, tau, rho, rk, self.operational)
        return {"found": True, "cf": cf, "quality": quality_profile(cf, p), "min_p": round(float(p.min()), 4),
                "l1_from_plan": round(float(np.abs(np.asarray(cf) - np.asarray(cf_plan)).sum() / 400.0), 4),
                "risk_margin": None if rk is None else rk.get("margin"),
                "constraints_ok": chk["ok"], "constraints_failed": chk["failed"],
                **({"alpha": res["alpha"]} if "alpha" in res else {})}

    # ------------------------------------------------------------ steps 1-5
    def assess(self, of: Sequence[float], cf_plan: Sequence[float], *, cf_current: Sequence[float] | None = None,
               tau: float | None = None, repair: bool = True, rho: float | None = None, explain: bool = True,
               risk: bool = True, repair_margin: float | None = None, pcf=None, rule: str | None = None,
               alternatives: bool | None = None) -> dict:
        """Build the assurance artifact and decide. Inputs are numbers only.
        rule / repair_margin / pcf override the defaults (used for offline ablation variants);
        alternatives=True adds the full trade-off table of step 3 (default: same as explain)."""
        tau = self.tau if tau is None else tau
        pcf = self.pcf if pcf is None else pcf
        rule = self.repair_rule if rule is None else rule
        repair_margin = self.repair_margin if repair_margin is None else repair_margin
        alternatives = explain if alternatives is None else alternatives
        of, cf_plan = [float(v) for v in of], [float(v) for v in cf_plan]
        x = cf_plan + of
        timing: dict[str, float] = {}
        t_all = time.perf_counter()

        # step 1: expected consequences (requirement probabilities of the plan)
        t0 = time.perf_counter()
        p = self.predict(np.asarray(x)[None, :])[0]
        timing["predict"] = _ms(t0)

        # steps 1+2: consequences of the adaptation current -> plan, per changed parameter
        cons = None
        if explain and cf_current is not None:
            t0 = time.perf_counter()
            cons = consequences(self.predict, cf_current, cf_plan, of, self.effect_eps)
            timing["consequences"] = _ms(t0)

        # step 2: why the plan's probabilities are what they are (global SHAP)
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

        # step 4: runtime constraints of the proposed configuration
        chk_plan = check_constraints(cf_plan, of, p, tau, rho, risk_plan, self.operational)

        # step 5 (with step 3 when the plan is rejected)
        plan_cf = None
        if chk_plan["ok"]:
            decision, executed, selected = ACCEPT, cf_plan, "plan"
        elif repair:
            t0 = time.perf_counter()
            plan_cf = self._repair(rule, of, cf_plan, tau + repair_margin, pcf, rho, tau)
            timing["plan_cf"] = _ms(t0)
            if plan_cf["found"]:
                decision, executed, selected = REPAIR, [float(v) for v in plan_cf["cf"]], rule
            else:
                decision, executed, selected = FALLBACK, self.fallback_cf, "safe_mode"
        else:
            decision, executed, selected = FALLBACK, self.fallback_cf, "safe_mode"

        # steps 3+4 for the artifact: all alternatives with their trade-offs
        alts = None
        if alternatives:
            t0 = time.perf_counter()
            alts = {}
            for r in [rule] + [v for v in self.rule_variants if v != rule]:
                res = plan_cf if (r == rule and plan_cf is not None) else \
                    self._repair(r, of, cf_plan, tau + repair_margin, pcf, rho, tau)
                alts[r] = self._alternative_entry(res, of, cf_plan, tau, rho, risk)
            alts["safe_mode"] = self._alternative_entry({"found": True, "cf": self.fallback_cf}, of, cf_plan,
                                                        tau, rho, risk)
            timing["alternatives"] = _ms(t0)

        risk_exec = risk_plan
        if risk and executed != cf_plan:
            t0 = time.perf_counter()
            risk_exec = risk_margin(self.predict, executed, of, tau, self.risk_step)
            timing["risk_cf_executed"] = _ms(t0)
        p_exec = p if executed == cf_plan else self.predict(np.asarray(executed + of)[None, :])[0]
        timing["total"] = _ms(t_all)

        art = {
            "situation": dict(zip(OF, of)),
            "current": None if cf_current is None else dict(zip(CF, map(float, cf_current))),
            "plan": dict(zip(CF, cf_plan)),
            "tau": tau,
            "rho": rho,
            # step 1
            "expected_satisfaction": {rid: {"p": round(float(p[i]), 4), "margin": round(float(p[i] - tau), 4)}
                                      for i, rid in enumerate(RIDS)},
            "min_p": round(float(p.min()), 4),
            "quality_plan": quality_profile(cf_plan, p),
            "consequences": cons,
            # step 2
            "attribution": attribution,
            "risk_counterfactual_plan": risk_plan,
            # step 4 (plan)
            "constraints_plan": chk_plan,
            # step 3 (+4 for each alternative)
            "repair_rule": rule,
            "plan_counterfactual": plan_cf,
            "alternatives": alts,
            # step 5
            "decision": decision,
            "selected": selected,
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

    def _search_with_margin(self, of, cf_plan, tau, rho, pcf=None, max_checks: int = 60,
                            tau_risk=None, mask=None) -> dict:
        """Rule nearest with a risk margin: nearest coarse-grid configuration that meets tau AND has
        risk margin >= rho. Candidates are checked in order of distance (at most max_checks)."""
        tau_risk = tau if tau_risk is None else tau_risk
        C, P, d, info = (pcf or self.pcf).ranked(of, cf_plan, tau)
        if mask is not None and len(C):
            keep = mask(C)
            C, P, d = C[keep], P[keep], d[keep]
        for k in range(min(len(C), max_checks)):
            if risk_margin(self.predict, C[k].tolist(), of, tau_risk, self.risk_step)["margin"] >= rho:
                return {"found": True, "rule": "nearest", "cf": [float(v) for v in C[k]],
                        "l1_distance": round(float(d[k]), 4),
                        "p_after": dict(zip(RIDS, np.round(P[k], 4).tolist())),
                        "min_p_after": float(P[k].min()), "n_checked": k + 1}
        return {"found": False, "rule": "nearest", "n_checked": int(min(len(C), max_checks)),
                "n_meeting_tau": int(len(C)), **info}

    # ------------------------------------------------------------ variants (offline, no extra LLM cost)
    def set_ensemble(self, ensemble, grid_step: float = 10, robust: bool = False) -> None:
        """Enable variant C-ENS: REPAIR must meet tau under every member of a model ensemble."""
        self.ens_pcf = PlanCounterfactual(ensemble.predict_proba, grid_step, 0, robust=robust)

    def decide_variants(self, of, cf_plan, base: dict, rhos=(), taus=(), repair_margins=()) -> dict:
        """Cheap re-decisions for ablations, re-using the base artifact (variant C)."""
        out = {"C": {"decision": base["decision"], "executed_cf": base["executed_cf_list"]}}
        accepted = base["decision"] == ACCEPT
        if accepted:
            out["C-CF"] = {"decision": ACCEPT, "executed_cf": [float(v) for v in cf_plan]}
        else:
            out["C-CF"] = {"decision": FALLBACK, "executed_cf": self.fallback_cf}
        alts = base.get("alternatives") or {}
        for r in self.rule_variants:                       # other step-3 rules (C-NEAR, C-EFF, ...)
            name = VARIANT_OF_RULE[r]
            if accepted:
                out[name] = out["C"]
            elif r in alts:
                a = alts[r]
                out[name] = ({"decision": REPAIR, "executed_cf": a["cf"]} if a["found"]
                             else {"decision": FALLBACK, "executed_cf": self.fallback_cf})
            else:
                a = self.assess(of, cf_plan, explain=False, risk=False, rule=r)
                out[name] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        for rho in rhos:
            a = self.assess(of, cf_plan, rho=rho, explain=False, risk=False)
            out[f"C+R{rho:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        for tau in taus:
            if abs(tau - base["tau"]) < 1e-12:
                continue
            a = self.assess(of, cf_plan, tau=tau, explain=False, risk=False)
            out[f"C@tau{tau:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        for m in repair_margins:
            if accepted:
                out[f"C-RM{m:g}"] = out["C"]
            else:
                a = self.assess(of, cf_plan, explain=False, risk=False, repair_margin=m)
                out[f"C-RM{m:g}"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        if getattr(self, "ens_pcf", None) is not None:
            if accepted:
                out["C-ENS"] = out["C"]
            else:
                a = self.assess(of, cf_plan, explain=False, risk=False, pcf=self.ens_pcf)
                out["C-ENS"] = {"decision": a["decision"], "executed_cf": a["executed_cf_list"]}
        return out

    # ------------------------------------------------------------ reporting only
    def rationale_check(self, of, cf_current, cf_plan, claims: list[dict], cons: dict | None = None) -> list[dict]:
        """Compare the planner's claimed effects with the Assurer's view of the adaptation (step 2
        change attribution for R1-R4; the documented proxies for mission speed / energy use).
        Not used for decisions."""
        if cons is None:
            cons = consequences(self.predict, cf_current, cf_plan, of, self.effect_eps)
        att = cons["attribution"]
        out = []
        for c in claims or []:
            fkey, attr = c.get("feature"), claim_attribute(c)
            if fkey not in CF_KEYS or attr not in ATTRIBUTES:
                out.append({"claim": c, "valid": False})
                continue
            j = CF_KEYS.index(fkey)
            actual = change_direction(float(cf_current[j]), float(cf_plan[j]))
            rec = {"claim": c, "valid": True, "attribute": attr, "actual_change": actual,
                   "change_matches_plan": c.get("change") == actual}
            if attr in RIDS:
                d = float(att[attr][fkey])
                eff = "improve" if d > self.effect_eps else ("worsen" if d < -self.effect_eps else "none")
                rec.update({"checkable": True, "model_delta_p": round(d, 4), "model_effect": eff})
            else:
                eff = efficiency_effect(attr, j, actual)
                if eff == "n/a":                            # the proxy does not depend on this CF
                    rec.update({"checkable": False, "model_effect": None, "consistent": None})
                    out.append(rec)
                    continue
                rec.update({"checkable": True, "model_effect": eff})
            rec["consistent"] = bool(rec["change_matches_plan"] and c.get("effect") == rec["model_effect"])
            out.append(rec)
        return out

    def statement(self, art: dict) -> str:
        tau = art["tau"]
        ps = {rid: v["p"] for rid, v in art["expected_satisfaction"].items()}
        low = min(ps, key=ps.get)
        d = art["decision"]
        s = []
        cons = art.get("consequences")
        if cons:                                            # steps 1+2
            trans = ", ".join(f"{rid} {cons['p_current'][rid]:.2f}->{cons['p_plan'][rid]:.2f}" for rid in RID_ORDER)
            s.append(f"Expected consequences of the proposed adaptation (predicted probability of satisfying "
                     f"each requirement, current -> proposed): {trans}.")
            bad = sorted(((ch["requirement_effects"][r], ch, r) for ch in cons["changes"]
                          for r in ch["undesirable"] if r in RIDS), key=lambda t: t[0])[:3]
            if bad:
                s.append("Main undesirable consequences: " + "; ".join(
                    f"{'raising' if ch['change'] == 'increase' else 'lowering'} {ch['name']} "
                    f"{ch['from']:.0f}->{ch['to']:.0f} is expected to lower P({r}) by {-v:.2f}"
                    for v, ch, r in bad) + ".")
            qc, qp = cons["quality_current"], cons["quality_plan"]
            s.append(f"Efficiency proxies: mission speed {qc['mission speed']:.2f}->{qp['mission speed']:.2f}, "
                     f"energy use {qc['energy use']:.2f}->{qp['energy use']:.2f}.")
        if d == ACCEPT:                                     # steps 4+5
            s.append(f"The plan meets the runtime constraints under the Assurer's requirement models "
                     f"(lowest predicted probability {low} = {ps[low]:.2f} >= tau = {tau}); it is accepted. "
                     f"This expresses confidence, not a guarantee.")
        else:
            failed = (art.get("constraints_plan") or {}).get("failed") or \
                [f"P({r}) >= {tau:g}" for r in sorted(ps) if ps[r] < tau]
            s.append(f"The plan is rejected: it is expected to violate {', '.join(failed)}.")
            pc = art.get("plan_counterfactual") or {}
            if d == REPAIR:
                changes = ", ".join(f"{n} {a:.0f}->{b:.0f}" for n, a, b in
                                    zip(CF, art["plan"].values(), pc["cf"]) if abs(a - b) > 1e-6)
                how = {"toward_safe": f"Moving the plan {pc.get('alpha', 0):.0%} of the way towards the safe mode",
                       "nearest": "The closest configuration expected to satisfy all requirements",
                       "efficient": "The most efficient configuration expected to satisfy all requirements"
                       }.get(pc.get("rule"), "The selected alternative")
                s.append(f"{how} changes {changes} (normalised L1 distance {pc.get('l1_distance', 0):.2f}); "
                         f"its lowest predicted probability is {pc['min_p_after']:.2f}; it is executed instead.")
            else:
                best = pc.get("best_min_p")
                where = ("between the plan and the safe mode" if pc.get("rule") == "toward_safe"
                         else "in the search space")
                s.append(f"No configuration {where} is expected to satisfy all requirements"
                         + (f" (best lowest probability {best:.2f})" if best is not None else "")
                         + f"; switching to safe mode {[round(v) for v in art['executed_cf_list']]}.")
            others = [(k, v) for k, v in (art.get("alternatives") or {}).items()
                      if k not in (art.get("repair_rule"), "safe_mode") and v.get("found")]
            if others:
                s.append("Other alternatives predicted to meet tau but not selected by the configured rule: "
                         + "; ".join(f"{k} {[round(c) for c in v['cf']]} (lowest probability {v['min_p']:.2f})"
                                     for k, v in others) + ".")
        r = art.get("risk_counterfactual_executed")
        if r and not r.get("already_below_tau") and r.get("weakest"):
            w = r["weakest"]
            s.append(f"Main risk: {w['requirement']} would drop below tau if {w['variable']} changed from "
                     f"{w['from']:.0f} to {w['to']:.0f} (risk margin {r['margin']:.2f}).")
        if r and r.get("firm_flip_fails"):
            s.append("The assessment also relies on the obstacle firmness staying as observed.")
        att = art.get("attribution")
        if att and d != FALLBACK and not cons:
            a = att[low]
            s.append(f"For {low}, the main configuration factors are "
                     + ", ".join(f"{n} ({v:+.2f})" for n, v in a["cf"][:2])
                     + "; the main environment factors are "
                     + ", ".join(f"{n} ({v:+.2f})" for n, v in a["of"][:2]) + ".")
        return " ".join(s)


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
