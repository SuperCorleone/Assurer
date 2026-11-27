"""M8: baseline B -- the same LLM checks its own plan (AgentSpec LLMSelfReflect style).

Loop: check(plan) -> approve: execute | reject: re-plan with the critique appended
(at most `max_revisions` times) -> still rejected: fall back to the same safe mode as
the Assurer. This is exactly the "same LLM generates and justifies its decision"
set-up that the advisor's point 2 warns about.
"""
from __future__ import annotations

from ebe.config import CF_KEYS
from ebe.planner.llm_client import validate_plan, validate_selfcheck
from ebe.planner.prompts import (PLAN_SCHEMA, SELFCHECK_SCHEMA, revision_messages,
                                 selfcheck_messages)

APPROVED, REVISED, FALLBACK, FAILED = "ACCEPT", "REVISED", "FALLBACK", "PLANNER_FAILURE"


def run_selfcheck(llm, situation: dict, plan: dict, fallback_cf: list[float], seed: int,
                  max_revisions: int = 2) -> dict:
    """plan: validated planner output (with the 4 CF keys). Returns the B decision record."""
    history, latency, calls = [], 0.0, 0
    current = plan
    for rnd in range(max_revisions + 1):
        chk = llm.chat_json(selfcheck_messages(situation, current), SELFCHECK_SCHEMA, "selfcheck",
                            seed=seed + 101 * rnd, validator=validate_selfcheck)
        calls += 1
        latency += chk.get("latency_s", 0.0) or 0.0
        if not chk["ok"]:
            history.append({"round": rnd, "check": None, "error": chk.get("errors")})
            # an unusable check is treated as a rejection
            verdict = {"verdict": "reject", "violated": [], "critique": ""}
        else:
            verdict = chk["parsed"]
            history.append({"round": rnd, "check": verdict, "plan": {k: current[k] for k in CF_KEYS}})
        if verdict["verdict"] == "approve":
            return {"decision": APPROVED if rnd == 0 else REVISED, "rounds": rnd,
                    "executed_cf": [current[k] for k in CF_KEYS], "final_plan": current,
                    "history": history, "llm_calls": calls, "llm_latency_s": round(latency, 3)}
        if rnd == max_revisions:
            break
        rev = llm.chat_json(revision_messages(situation, current, verdict), PLAN_SCHEMA, "plan",
                            seed=seed + 1009 * (rnd + 1), validator=validate_plan)
        calls += 1
        latency += rev.get("latency_s", 0.0) or 0.0
        if not rev["ok"]:
            history.append({"round": rnd, "revision_error": rev.get("errors")})
            break
        current = rev["parsed"]
    return {"decision": FALLBACK, "rounds": len([h for h in history if h.get("check") is not None]),
            "executed_cf": list(fallback_cf), "final_plan": None, "history": history,
            "llm_calls": calls, "llm_latency_s": round(latency, 3)}
