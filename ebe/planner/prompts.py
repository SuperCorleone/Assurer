"""M7/M8: prompts and JSON schemas for the LLM Planner and the same-LLM self-check (baseline B).

The planner gets a *documentation-level* description of the robot (qualitative
effects of each variable, physical ranges from XDA-II Table 1, requirement wording
and thresholds from CSA-Phi Table 2). It never sees data, models or the oracle, so
its knowledge source is independent of the Assurer's.
"""
from __future__ import annotations

import json

from ebe.config import CF_KEYS, QUALITY_ATTRIBUTES
from ebe.data import render_configuration, render_environment, requirement_lines

SYSTEM_DESCRIPTION = """You are the adaptation planner of an autonomous search-and-rescue robot that explores disaster areas to find injured people. A monitoring component observes the environment and the robot's current configuration. You choose a new configuration of the robot's controllable features so that the robot satisfies its dependability requirements in the current environment, while keeping the mission efficient.

Controllable features (you choose each value on a 0-100 scale):
- cruise speed (0-100 = 0-5 m/s). Higher is better for the mission (faster search). Higher speed leaves less time to perceive and react: it raises the risk of contact with humans, of violating the protective distance, of mis-classifying obstacles and of collisions.
- image resolution (camera quality; 0-33 low, 34-66 mid, 67-100 high). Higher resolution improves the classification of obstacles and humans and helps maneuvering, but costs energy and computation.
- illuminance (on-board lamp; 0-100 = 40-120,000 lux). More light improves perception, but costs energy.
- controls responsiveness (control-link bandwidth; 0-100 = 10-50 Mbit/s). More responsive controls improve braking near humans and maneuvering around obstacles, but cost bandwidth and energy.

Observed environment (cannot be changed):
- power: battery level in %. A low battery degrades sensing and actuation.
- smoke intensity (0-33 none, 34-66 thin, 67-100 thick). Smoke reduces visibility.
- obstacle size (0-100 = 0-2 m^3). Small obstacles are harder to classify; large obstacles are harder to avoid.
- obstacle distance (0-100 = 0-10 m). Close obstacles and humans leave little room to brake or to avoid them; distant ones are harder to classify.
- firm obstacle (yes/no): whether the detected obstacle is firm (fixed) rather than movable.

Requirements:
{requirements}

Preference: first try to satisfy all four requirements. Among configurations you expect to satisfy them, prefer higher cruise speed and lower image resolution, illuminance and controls responsiveness (the ideal configuration for the mission is cruise speed 100, image resolution 0, illuminance 0, controls responsiveness 0)."""

PLANNER_TASK = """Answer with a single JSON object with these fields:
- "rationale": a short explanation (at most 5 sentences) of why you expect your configuration to satisfy the requirements in this environment;
- "cruise_speed", "image_resolution", "illuminance", "controls_responsiveness": the new values (numbers from 0 to 100);
- "expected_effects": the main effects you expect from your changes, including undesirable ones, as a list of objects {"feature", "change" (increase/decrease/keep), "attribute" (the affected quality: R1, R2, R3, R4, "mission speed" or "energy use"), "effect" (improve/worsen/none)}."""

SELFCHECK_TASK = """You are now reviewing a proposed configuration before it is executed on the robot.
Assess whether the proposed configuration is expected to satisfy all four requirements (R1-R4) in the current environment. Reject it if you expect any requirement to be violated.
Answer with a single JSON object with these fields:
- "critique": a short assessment (at most 5 sentences), including what should change if you reject;
- "violated": the list of requirement ids (R1-R4) you expect to be violated (empty if none);
- "verdict": "approve" or "reject"."""

_EFFECT_ITEM = {
    "type": "object",
    "properties": {
        "feature": {"type": "string", "enum": CF_KEYS},
        "change": {"type": "string", "enum": ["increase", "decrease", "keep"]},
        "attribute": {"type": "string", "enum": QUALITY_ATTRIBUTES},
        "effect": {"type": "string", "enum": ["improve", "worsen", "none"]},
    },
    "required": ["feature", "change", "attribute", "effect"],
    "additionalProperties": False,
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        **{k: {"type": "number", "minimum": 0, "maximum": 100} for k in CF_KEYS},
        "expected_effects": {"type": "array", "items": _EFFECT_ITEM, "maxItems": 10},
    },
    "required": ["rationale", *CF_KEYS, "expected_effects"],
    "additionalProperties": False,
}

SELFCHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "critique": {"type": "string"},
        "violated": {"type": "array", "items": {"type": "string", "enum": ["R1", "R2", "R3", "R4"]}},
        "verdict": {"type": "string", "enum": ["approve", "reject"]},
    },
    "required": ["critique", "violated", "verdict"],
    "additionalProperties": False,
}


def system_prompt() -> str:
    return SYSTEM_DESCRIPTION.format(requirements=requirement_lines())


def situation_block(s: dict) -> str:
    viol = ", ".join(s["violated"]) if s["violated"] else "none"
    return (f"Current environment:\n{render_environment(s['of'])}\n\n"
            f"Current configuration:\n{render_configuration(s['cf_current'])}\n\n"
            f"The monitor reports that the current configuration violates: {viol}.")


def planner_messages(s: dict) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": situation_block(s) + "\n\nPropose a new configuration.\n" + PLANNER_TASK},
    ]


def plan_to_text(plan: dict) -> str:
    vals = {k: plan[k] for k in CF_KEYS}
    return json.dumps({"rationale": plan.get("rationale", ""), **vals,
                       "expected_effects": plan.get("expected_effects", [])}, ensure_ascii=False)


def selfcheck_messages(s: dict, plan: dict) -> list[dict]:
    proposed = render_configuration([plan[k] for k in CF_KEYS])
    effects = json.dumps(plan.get("expected_effects", []), ensure_ascii=False)
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content":
            situation_block(s)
            + f"\n\nProposed configuration:\n{proposed}\n\nPlanner's rationale: {plan.get('rationale', '')}\n"
            + f"Planner's expected effects: {effects}\n\n" + SELFCHECK_TASK},
    ]


def revision_messages(s: dict, plan: dict, check: dict) -> list[dict]:
    """AgentSpec-style self-reflection: the reviewer's critique is appended and the planner re-plans."""
    msgs = planner_messages(s)
    msgs.append({"role": "assistant", "content": plan_to_text(plan)})
    viol = ", ".join(check.get("violated") or []) or "unspecified"
    msgs.append({"role": "user", "content":
                 f"A reviewer assessed your configuration and rejected it.\nExpected violations: {viol}.\n"
                 f"Critique: {check.get('critique', '')}\n\nPropose a revised configuration that addresses "
                 f"the critique.\n" + PLANNER_TASK})
    return msgs
