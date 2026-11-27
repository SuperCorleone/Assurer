"""M2a: one run of the XDA-II MDP simulator (mdp_simulator 0.1.12) for one RR configuration.

Mirrors MDP_Dataset_Builder/utils/executor.py::__single_execution, with fixes so it
can be called repeatedly from worker processes:

* the semantic-space variables are built from the vendored robot.py directly
  (the simulator's importer needs a CWD-relative module path);
* global simulator state is reset before every run (pub/sub subscriptions and the
  monitor's ``pending`` dict, which otherwise leaks between runs);
* the simulator's own CLI parser sees an empty argv (it would otherwise pick up
  flags such as ``-n``/``-o`` from our command line);
* numpy's global RNG is seeded per run, so results are reproducible;
* stdout chatter ("Execution duration ...", debug prints) is swallowed.

We record, for every prior-carrying action, the true (semantic-space modified)
transition probabilities, the posterior mean, the 80% HDI and the Dirichlet
counts. Satisfaction for any threshold set (v1/v2/v3) and any check (hdi /
expected / true) is derived from these numbers afterwards, so one simulation
serves all threshold sets.
"""
from __future__ import annotations

import contextlib
import io
import random
import sys
import time
from typing import Sequence

import numpy as np

from ebe.config import FEATURES, RR_MODEL_DIR
from ebe.oracle.constraints import PRIOR_ACTIONS, all_satisfaction

# value domains as in XDA-II RescueRobot/config.py SS_VARIABLES (executor casts with these)
_DOMAIN = {name: float for name in FEATURES}
_DOMAIN["power"] = int
_DOMAIN["firm obstacle"] = int

_PATCHED = False


def _rr_ss_variables():
    from mdp_simulator.mdp.semantic_space_variable import SemanticSpaceVariable
    from ebe.oracle.rr_model import robot
    return [SemanticSpaceVariable(v) for v in robot.SemanticSpaceVariable]


def _patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import mdp_simulator
    import mdp_simulator.utils.helpers as helpers
    from mdp_simulator.utils.enums import LogTypes

    helpers.semantic_space_variables_importer = lambda _folder: _rr_ss_variables()
    mdp_simulator.config.FOLDER_NAME = str(RR_MODEL_DIR)
    mdp_simulator.config.DEBUG_LEVEL = LogTypes.ERROR
    mdp_simulator.config.OUTPUT_FOLDER_NAME = None
    mdp_simulator.config.RANDOM_MDP = None
    _PATCHED = True


def to_ss_values(x: Sequence[float]) -> dict:
    """9 values in FEATURES order -> simulator starting values (clipped, domain-cast)."""
    if len(x) != len(FEATURES):
        raise ValueError(f"expected {len(FEATURES)} values, got {len(x)}")
    out = {}
    for name, v in zip(FEATURES, x):
        v = float(v)
        if name == "firm obstacle":
            v = 1.0 if v >= 0.5 else 0.0
        v = min(max(v, 0.0), 100.0)
        out[name] = _DOMAIN[name](v)
    return out


def simulate(x: Sequence[float], seed: int, n_steps: int = 10000) -> dict:
    """Run the MDP simulator once. Returns a JSON-serialisable record."""
    _patch()
    import mdp_simulator
    import mdp_simulator.subscribers.monitor as monitor
    from mdp_simulator.utils.context import Context

    values = to_ss_values(x)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    Context.unsubscribe_all()
    monitor.pending = dict()
    mdp_simulator.config.MAX_STEPS = int(n_steps)

    old_argv = sys.argv
    sys.argv = [old_argv[0] if old_argv else "ebe"]
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mdp = mdp_simulator.run(override_ss_variables_starting_value=values)
    finally:
        sys.argv = old_argv
    seconds = time.perf_counter() - t0
    if mdp is None:
        raise RuntimeError(f"simulation failed for {values}")

    states = mdp.get_states_dictionary()
    actions = {}
    for s, a in PRIOR_ACTIONS:
        act = states[s].get_action(a)
        actions[f"{s}.{a}"] = {
            "true": [float(p) for p in act.get_probabilities()],
            "expected": [float(p) for p in act.get_expected()],
            "hdi": [[float(lo), float(hi)] for lo, hi in act.get_hdi()],
            "counts": [int(c) for c in act.get_prior()],
        }
    return {
        "x": [float(v) for v in x],
        "seed": int(seed),
        "n_steps": int(n_steps),
        "seconds": round(seconds, 4),
        "actions": actions,
        "sat": all_satisfaction(actions),
    }
