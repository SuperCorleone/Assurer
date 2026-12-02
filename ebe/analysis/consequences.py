"""RQ2 (framework steps 1-2): are the predicted consequences of an adaptation right?

For every plan and every configuration parameter the planner changed, three views of the
parameter's effect on each requirement R1-R4:
* Assurer: change attribution on its requirement models (artifact["consequences"]),
* LLM:     the planner's own claim in "expected_effects" (if it made one for that pair),
* truth:   the same decomposition (exact Shapley over the 4 CFs, current -> plan) applied to the
           simulator's exact transition probabilities (analytic oracle): the margin of each
           requirement's constraint under the configured thresholds.
This side-steps the base-rate problem of plan-level detection metrics (almost all LLM plans
fail): it asks whether the stated consequences point in the right direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ebe.assurer.explain import baseline_shapley
from ebe.assurer.framework import claim_attribute
from ebe.config import CF_KEYS, RID2IDX, RID_ORDER, RIDS

TRUE_EPS = 0.005      # |true contribution| (probability margin) below this counts as "no effect"


def _effect(v: float, eps: float) -> str:
    return "improve" if v > eps else ("worsen" if v < -eps else "none")


def true_attribution(A, cf_current, cf_plan, of, version: str = "v1") -> np.ndarray:
    """(4 requirements in RIDS order, 4 CFs) Shapley decomposition of the change in the true
    constraint margins between the current configuration and the plan."""
    def value(X):
        return np.array([A.margins(list(x), version) for x in X])
    phi, _, _ = baseline_shapley(value, list(cf_plan) + list(of), list(cf_current) + list(of))
    return phi


def consequence_table(plans: dict, sits: dict, arts: dict, version: str = "v1") -> pd.DataFrame:
    """One row per (plan, changed CF, requirement). plans: key -> plan record; sits: id -> situation;
    arts: key -> {"artifact": ...}."""
    from ebe.oracle.analytic import get_analytic
    A = get_analytic()
    rows = []
    for key, p in plans.items():
        if key not in arts:
            continue
        cons = arts[key]["artifact"].get("consequences")
        if not cons:
            continue
        s = sits[key[0]]
        cur, plan, of = s["cf_current"], p["cf_plan"], s["of"]
        phi_t = true_attribution(A, cur, plan, of, version)
        claims = p.get("plan", {}).get("expected_effects", []) or []
        eps = cons.get("eps", 0.02)
        for ch in cons["changes"]:
            j = CF_KEYS.index(ch["feature"])
            for rid in RID_ORDER:
                cl = next((c for c in claims if c.get("feature") == ch["feature"]
                           and claim_attribute(c) == rid), None)
                pm, pt = ch["requirement_effects"][rid], float(phi_t[RID2IDX[rid], j])
                rows.append({"situation_id": key[0], "sample_id": key[1], "feasible": s.get("feasible"),
                             "feature": ch["feature"], "change": ch["change"], "delta_cf": ch["to"] - ch["from"],
                             "requirement": rid, "phi_model": pm, "effect_model": _effect(pm, eps),
                             "phi_true": round(pt, 5), "effect_true": _effect(pt, TRUE_EPS),
                             "llm_claimed": cl is not None,
                             "llm_effect": None if cl is None else cl.get("effect"),
                             "llm_change_ok": None if cl is None else cl.get("change") == ch["change"]})
    return pd.DataFrame(rows)


def _scores(pred: pd.Series, truth: pd.Series, all_truth_worsen: int | None = None) -> dict:
    stated = pred != "none"
    w_pred, w_true = pred == "worsen", truth == "worsen"
    return {"pairs": len(pred), "agreement": float((pred == truth).mean()) if len(pred) else np.nan,
            "stated_effects": int(stated.sum()),
            "direction_correct_of_stated": float((pred[stated] == truth[stated]).mean()) if stated.any() else np.nan,
            "undesirable_flagged": int(w_pred.sum()),
            "undesirable_precision": float(w_true[w_pred].mean()) if w_pred.any() else np.nan,
            "undesirable_recall": (float((w_pred & w_true).sum() / max(all_truth_worsen, 1))
                                   if all_truth_worsen is not None else
                                   float(w_pred[w_true].mean()) if w_true.any() else np.nan)}


def consequence_summary(CT: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of the stated consequences against the truth, for the Assurer and the LLM."""
    if CT is None or CT.empty:
        return pd.DataFrame()
    out = []
    strata = [("all", CT)]
    if "feasible" in CT:
        strata.append(("feasible", CT[CT.feasible == True]))      # noqa: E712
    for st, d in strata:
        if d.empty:
            continue
        n_true_worsen = int((d.effect_true == "worsen").sum())
        base = {"stratum": st, "true_improve": float((d.effect_true == "improve").mean()),
                "true_worsen": float((d.effect_true == "worsen").mean())}
        out.append({**base, "source": "Assurer (every changed parameter x requirement)",
                    **_scores(d.effect_model, d.effect_true)})
        c = d[d.llm_claimed]
        # an LLM claim is right only if it also describes the actual change of the plan
        llm_pred = c.llm_effect.where(c.llm_change_ok.astype(bool), "wrong-change")
        out.append({**base, "source": "LLM claims", **_scores(llm_pred, c.effect_true, n_true_worsen)})
        out.append({**base, "source": "Assurer on the LLM-claimed pairs", **_scores(c.effect_model, c.effect_true)})
    return pd.DataFrame(out)


__all__ = ["consequence_table", "consequence_summary", "true_attribution", "TRUE_EPS", "RIDS"]
