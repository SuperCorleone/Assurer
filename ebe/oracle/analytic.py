"""M2b: analytic oracle -- exact transition probabilities of the RR MDP for a
configuration, without running the simulation.

It reuses the simulator's own code path (MDPLoader for the base probabilities and
SemanticSpaceVariable.compute_probability, i.e. the same float16 casts and
normalisation, applied in the same variable order as SemanticSpace), so the
probabilities are identical to those the simulator samples from. The simulator's
verdict additionally depends on sampling noise and its 80%-HDI overlap check,
so "true" satisfaction is a deterministic proxy, not the ground truth.

Under the v1 thresholds all CF effects are monotone (higher speed, lower
resolution / illuminance / responsiveness only move probability mass towards bad
outcomes) and vanish at MAX_SAFETY_CF, so a situation is feasible iff it is
satisfied at MAX_SAFETY_CF. For v2/v3 (which also cap "good" outcomes) we fall
back to a grid search.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

from ebe.config import CF, FEATURES, RR_MODEL_DIR
from ebe.oracle.constraints import (ACTION_KEYS, CONSTRAINT_SETS, PRIOR_ACTIONS,
                                    check_points, margin_to_bounds)
from ebe.oracle.simulator import to_ss_values

MAX_SAFETY_CF = [0.0, 100.0, 100.0, 100.0]


class AnalyticRR:
    def __init__(self) -> None:
        from mdp_simulator.mdp.mdp_loader import MDPLoader
        from mdp_simulator.mdp.semantic_space_variable import SemanticSpaceVariable
        from ebe.oracle.rr_model import robot

        states = MDPLoader(str(RR_MODEL_DIR)).get_mdp_configs()[0]
        self._base = {f"{s}.{a}": states[s].get_action(a).get_starting_probabilities().copy()
                      for s, a in PRIOR_ACTIONS}
        self._vars = [SemanticSpaceVariable(v) for v in robot.SemanticSpaceVariable]
        self._by_name = {v.get_name(): v for v in self._vars}
        # same construction as SemanticSpace.__init__: variables in robot.py list order
        self._combos: dict[str, list] = {}
        for var in self._vars:
            for c in var.get_combinations():
                key = f"{c['StateId']}.{c['ActionId']}"
                self._combos.setdefault(key, []).append(var)

    def probabilities(self, x: Sequence[float]) -> dict[str, list[float]]:
        values = to_ss_values(x)
        for name, v in values.items():
            self._by_name[name].set_value(v)
        out = {}
        for key in ACTION_KEYS:
            s, a = key.split(".")
            p = self._base[key].copy()
            for var in self._combos.get(key, []):
                p = var.compute_probability(s, a, p)
            out[key] = [float(v) for v in p]
        return out

    def satisfied(self, x: Sequence[float], version: str = "v1") -> list[bool]:
        pts = self.probabilities(x)
        return [check_points(pts, c) for c in CONSTRAINT_SETS[version]]

    def margins(self, x: Sequence[float], version: str = "v1") -> list[float]:
        pts = self.probabilities(x)
        return [margin_to_bounds(pts, c) for c in CONSTRAINT_SETS[version]]

    def satisfied_many(self, X: Iterable[Sequence[float]], version: str = "v1") -> np.ndarray:
        return np.array([self.satisfied(x, version) for x in X], dtype=bool)

    # ------------------------------------------------------------ feasibility
    def feasible(self, of: Sequence[float], version: str = "v1", grid_step: float = 20.0) -> bool:
        """Is there a CF that satisfies all four requirements for this OF (5 values)?"""
        of = list(of)
        if version == "v1":
            return all(self.satisfied(MAX_SAFETY_CF + of, version))
        g = np.arange(0.0, 100.0 + 1e-9, grid_step)
        for cf in itertools.product(g, g, g, g):
            if all(self.satisfied(list(cf) + of, version)):
                return True
        return False


@lru_cache(maxsize=1)
def get_analytic() -> AnalyticRR:
    return AnalyticRR()


def cf_of_to_x(cf: Sequence[float], of: Sequence[float]) -> list[float]:
    assert len(cf) == len(CF)
    x = list(cf) + list(of)
    assert len(x) == len(FEATURES)
    return x
