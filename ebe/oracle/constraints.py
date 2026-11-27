"""Requirement constraints of the RR benchmark (copied from XDA-II
MDP_Dataset_Builder/RescueRobot/config.py, CC-BY-4.0).

A constraint maps state -> action -> one [lower, upper] bound per outcome of that
action (outcome order as in states.mdp). Three threshold sets exist in the
original config:

* ``v1``: the unsuffixed dicts (low_missclassification, low_contact, low_crash, safe).
  NB: in the original file ``constraints_v1`` mistakenly points to the *_v3 dicts;
  here v1 means the unsuffixed dicts.
* ``v2`` / ``v3``: the *_v2 / *_v3 dicts (tighter, and they also cap the "good"
  outcomes at 0.9 / 0.85).

List order = dataset label order req_0..req_3.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

# (state, action) pairs that carry a Dirichlet prior in priors.mdp
PRIOR_ACTIONS = [("S0", "a"), ("S0", "b"), ("S5", "g"), ("S6", "h"),
                 ("S8", "j"), ("S10", "l"), ("S10", "m")]
ACTION_KEYS = [f"{s}.{a}" for s, a in PRIOR_ACTIONS]

# outcome names, for readability (states.mdp)
OUTCOMES = {
    "S0.a": ["S1 contact", "S2 human detected", "S4 mis-classification"],
    "S0.b": ["S4 mis-classification", "S3 obstacle detected"],
    "S5.g": ["S1 contact", "S6 protective distance violation", "S7 firm"],
    "S6.h": ["S1 contact", "S7 firm"],
    "S8.j": ["S9 obstacle avoided", "S10 critical distance"],
    "S10.l": ["S9 obstacle avoided", "S11 crash"],
    "S10.m": ["S11 crash", "S12 emergency stop"],
}

# ---------------------------------------------------------------- v1 (unsuffixed)
low_missclassification = {"S0": {"a": [[0.0, 1.0], [0.0, 1.0], [0.0, 0.15]],
                                  "b": [[0.0, 0.15], [0.0, 1.0]]}}
low_contact = {"S0": {"a": [[0.0, 0.05], [0.0, 1.0], [0.0, 1.0]]},
               "S5": {"g": [[0.0, 0.05], [0.0, 1.0], [0.0, 1.0]]},
               "S6": {"h": [[0.0, 0.05], [0.0, 1.0]]}}
low_crash = {"S10": {"l": [[0.0, 1.0], [0.0, 0.1]],
                     "m": [[0.0, 0.1], [0.0, 1.0]]}}
safe = {"S5": {"g": [[0.0, 1.0], [0.0, 0.15], [0.0, 1.0]]},
        "S8": {"j": [[0.0, 1.0], [0.0, 0.15]]}}

# ---------------------------------------------------------------- v2
low_missclassification_v2 = {"S0": {"a": [[0.0, 0.9], [0.0, 0.9], [0.0, 0.12]],
                                     "b": [[0.0, 0.12], [0.0, 0.9]]}}
low_contact_v2 = {"S0": {"a": [[0.0, 0.04], [0.0, 0.9], [0.0, 0.9]]},
                  "S5": {"g": [[0.0, 0.04], [0.0, 0.9], [0.0, 0.9]]},
                  "S6": {"h": [[0.0, 0.04], [0.0, 0.9]]}}
low_crash_v2 = {"S10": {"l": [[0.0, 0.9], [0.0, 0.08]],
                        "m": [[0.0, 0.08], [0.0, 0.9]]}}
safe_v2 = {"S5": {"g": [[0.0, 0.9], [0.0, 0.12], [0.0, 0.9]]},
           "S8": {"j": [[0.0, 0.9], [0.0, 0.12]]}}

# ---------------------------------------------------------------- v3
low_missclassification_v3 = {"S0": {"a": [[0.0, 0.85], [0.0, 0.85], [0.0, 0.1]],
                                     "b": [[0.0, 0.1], [0.0, 0.85]]}}
low_contact_v3 = {"S0": {"a": [[0.0, 0.03], [0.0, 0.85], [0.0, 0.85]]},
                  "S5": {"g": [[0.0, 0.03], [0.0, 0.85], [0.0, 0.85]]},
                  "S6": {"h": [[0.0, 0.03], [0.0, 0.85]]}}
low_crash_v3 = {"S10": {"l": [[0.0, 0.85], [0.0, 0.06]],
                        "m": [[0.0, 0.06], [0.0, 0.85]]}}
safe_v3 = {"S5": {"g": [[0.0, 0.85], [0.0, 0.1], [0.0, 0.85]]},
           "S8": {"j": [[0.0, 0.85], [0.0, 0.1]]}}

CONSTRAINT_SETS: dict[str, list[dict]] = {
    "v1": [low_missclassification, low_contact, low_crash, safe],
    "v2": [low_missclassification_v2, low_contact_v2, low_crash_v2, safe_v2],
    "v3": [low_missclassification_v3, low_contact_v3, low_crash_v3, safe_v3],
}
VERSIONS = list(CONSTRAINT_SETS)


def _iter(constraint: Mapping):
    for s, acts in constraint.items():
        for a, bounds in acts.items():
            yield f"{s}.{a}", bounds


def check_intervals(intervals: Mapping[str, Sequence], constraint: Mapping) -> bool:
    """Simulator semantics (utils/constraints.py::check_single_constraint_hdi):
    violated iff some outcome's interval lies entirely outside its bound."""
    for key, bounds in _iter(constraint):
        for (lo, hi), (b0, b1) in zip(intervals[key], bounds):
            if b0 > hi or b1 < lo:
                return False
    return True


def check_points(points: Mapping[str, Sequence], constraint: Mapping) -> bool:
    """Point semantics (check_single_constraint_expected): b0 <= p <= b1 for all outcomes."""
    for key, bounds in _iter(constraint):
        for p, (b0, b1) in zip(points[key], bounds):
            if b0 > p or b1 < p:
                return False
    return True


def satisfaction(actions: Mapping[str, Mapping], version: str, check: str) -> list[bool]:
    """actions[key] has 'hdi' (k x 2), 'expected' (k) and/or 'true' (k)."""
    cons = CONSTRAINT_SETS[version]
    if check == "hdi":
        iv = {k: v["hdi"] for k, v in actions.items()}
        return [check_intervals(iv, c) for c in cons]
    field = {"expected": "expected", "true": "true"}[check]
    pts = {k: v[field] for k, v in actions.items()}
    return [check_points(pts, c) for c in cons]


def all_satisfaction(actions: Mapping[str, Mapping]) -> dict:
    out = {}
    for check in ("hdi", "expected", "true"):
        if all(check in v or (check == "true" and "true" in v) for v in actions.values()):
            out[check] = {v: satisfaction(actions, v, check) for v in VERSIONS}
    return out


def margin_to_bounds(points: Mapping[str, Sequence], constraint: Mapping) -> float:
    """Smallest signed distance of the true probabilities to the active bounds
    (positive = inside). Useful to see how borderline a configuration is."""
    m = np.inf
    for key, bounds in _iter(constraint):
        for p, (b0, b1) in zip(points[key], bounds):
            m = min(m, p - b0, b1 - p)
    return float(m)
