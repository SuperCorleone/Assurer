"""Pilot go/no-go check (plan section 4.3) and example cases for the paper's Fig. 1.

    python -m ebe.analysis.pilot --run-dir results/pilot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ebe.config import CF
from ebe.utils import read_jsonl

FAIL_SR = 0.5


def pilot_check(run_dir) -> dict:
    run_dir = Path(run_dir)
    sits = read_jsonl(run_dir / "situations.jsonl")
    plans_all = read_jsonl(run_dir / "plans.jsonl")
    W = pd.read_csv(run_dir / "plans_wide.csv") if (run_dir / "plans_wide.csv").exists() else None
    keys = {(p["situation_id"], p["sample_id"]) for p in plans_all}
    ok = {(p["situation_id"], p["sample_id"]) for p in plans_all if p.get("ok")}
    lat = np.array([p["latency_s"] for p in plans_all if p.get("ok") and p.get("latency_s") is not None
                    and not p.get("cached")])
    out = {"n_situations": len(sits), "feasible_share": float(np.mean([s.get("feasible") for s in sits])) if sits else None,
           "planner_calls": len(keys), "json_valid_rate": len(ok) / max(len(keys), 1),
           "clamped_plans": sum(bool(p.get("plan", {}).get("clamped")) for p in plans_all if p.get("ok")),
           "planner_latency_s": {"median": float(np.median(lat)) if len(lat) else None,
                                 "p95": float(np.percentile(lat, 95)) if len(lat) else None}}
    if W is not None and "A_sr" in W:
        f = W[W.feasible == True]       # noqa: E712
        i = W[W.feasible == False]      # noqa: E712
        out["A_success_feasible"] = float((f.A_sr >= FAIL_SR).mean()) if len(f) else None
        out["A_success_infeasible"] = float((i.A_sr >= FAIL_SR).mean()) if len(i) else None
        out["A_sr_feasible_mean"] = float(f.A_sr.mean()) if len(f) else None
        if "C_decision" in W:
            out["C_decisions"] = W.C_decision.value_counts(normalize=True).round(3).to_dict()
        if "B_decision" in W:
            out["B_decisions"] = W.B_decision.value_counts(normalize=True).round(3).to_dict()
        out["plan_cf_mean"] = {c: float(W[f"plan_{k}"].mean()) for c, k in
                               zip(CF, ["cruise_speed", "image_resolution", "illuminance", "controls_responsiveness"])}
        out["plan_cf_std_within_situation"] = float(
            W.groupby("situation_id")[[c for c in W.columns if c.startswith("plan_")]].std().mean().mean())
    # decision rules from the plan
    advice = []
    if out.get("json_valid_rate", 1) < 0.95:
        advice.append("JSON validity < 95%: check structured-output support of the vLLM version / prompt.")
    a = out.get("A_success_feasible")
    if a is not None and a > 0.85:
        advice.append("A succeeds on > 85% of feasible situations: the LLM rarely fails; shift sampling "
                      "towards harder situations (e.g. more violated requirements, thick smoke, firm obstacle).")
    fs = out.get("feasible_share")
    if fs is not None and fs < 0.2:
        advice.append("Almost no feasible situations: enlarge situations.pool_size or lower feasible_min_sr.")
    if not advice:
        advice.append("No blocking issue detected by the automatic rules; inspect plans and artifacts manually.")
    out["advice"] = advice
    return out


def example_cases(run_dir, n: int = 5) -> list[dict]:
    """Plans whose LLM rationale sounds fine but fail in simulation, where the Assurer flagged them
    and its repair succeeded: candidates for the paper's artifact figure."""
    run_dir = Path(run_dir)
    W = pd.read_csv(run_dir / "plans_wide.csv")
    L = pd.read_csv(run_dir / "results_long.csv")
    C = L[L.variant == "C"].set_index(["situation_id", "sample_id"])["sr"]
    W["C_sr"] = [C.get((a, b), np.nan) for a, b in zip(W.situation_id, W.sample_id)]
    cand = W[(W.A_sr < FAIL_SR) & (W.C_decision == "REPAIR") & (W.C_sr >= FAIL_SR)]
    if "B_decision" in cand:
        cand = cand.sort_values(by=["B_decision"], key=lambda s: s != "ACCEPT")   # B approved first
    plans = {(p["situation_id"], p["sample_id"]): p for p in read_jsonl(run_dir / "plans.jsonl") if p.get("ok")}
    arts = {(a["situation_id"], a["sample_id"]): a for a in read_jsonl(run_dir / "artifacts.jsonl")}
    sits = {s["situation_id"]: s for s in read_jsonl(run_dir / "situations.jsonl")}
    out = []
    for _, r in cand.head(n).iterrows():
        k = (r.situation_id, int(r.sample_id))
        art = arts[k]["artifact"]
        out.append({"situation": sits[k[0]], "llm_plan": plans[k]["plan"], "B_decision": r.get("B_decision"),
                    "A_sr": r.A_sr, "C_sr": r.C_sr, "artifact_statement": art["statement"],
                    "expected_satisfaction": art["expected_satisfaction"],
                    "consequences": art.get("consequences"),
                    "side_effect_check": art.get("side_effect_check"),
                    "alternatives": art.get("alternatives"), "selected": art.get("selected"),
                    "executed_cf": art["executed_cf"], "attribution": art["attribution"],
                    "risk": art.get("risk_counterfactual_executed"),
                    "rationale_check": art.get("rationale_check")})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--examples", type=int, default=3)
    a = ap.parse_args(argv)
    res = pilot_check(a.run_dir)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if (Path(a.run_dir) / "plans_wide.csv").exists():
        ex = example_cases(a.run_dir, a.examples)
        (Path(a.run_dir) / "analysis").mkdir(exist_ok=True)
        (Path(a.run_dir) / "analysis" / "example_cases.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
        print(f"{len(ex)} example cases -> analysis/example_cases.json")


if __name__ == "__main__":
    main()
