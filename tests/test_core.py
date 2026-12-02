"""Fast unit tests (no GPU, a few seconds). Run: python -m pytest -q tests"""
import itertools

import numpy as np
import pytest

from ebe.config import FEATURES, IDEAL_CF, OF, RIDS


# ---------------------------------------------------------------- oracle
def test_analytic_matches_simulator_probabilities():
    from ebe.oracle.analytic import get_analytic
    from ebe.oracle.simulator import simulate
    rng = np.random.default_rng(0)
    A = get_analytic()
    for _ in range(3):
        x = list(rng.uniform(0, 100, 9))
        x[8] = float(rng.integers(0, 2))
        rec = simulate(x, seed=1, n_steps=200)
        p = A.probabilities(x)
        for k, v in rec["actions"].items():
            assert np.allclose(v["true"], p[k]), k


def test_simulator_is_reproducible_with_seed():
    from ebe.oracle.simulator import simulate
    x = [50, 50, 50, 50, 50, 50, 50, 50, 0]
    a, b = simulate(x, seed=7, n_steps=500), simulate(x, seed=7, n_steps=500)
    assert a["sat"] == b["sat"]
    assert a["actions"]["S0.a"]["hdi"] == b["actions"]["S0.a"]["hdi"]


def test_cf_effects_monotone_under_v1():
    """Safer CF (lower speed, more perception) never lowers the v1 margins."""
    from ebe.oracle.analytic import MAX_SAFETY_CF, get_analytic
    A = get_analytic()
    of = [60, 40, 50, 30, 0]
    m_safe = A.margins(MAX_SAFETY_CF + of)
    for cf in ([50, 50, 50, 50], [95, 5, 5, 5], [100, 0, 0, 0]):
        m = A.margins(cf + of)
        assert all(ms >= mm - 1e-3 for ms, mm in zip(m_safe, m))


# ---------------------------------------------------------------- assurer
class _ToyModels:
    """p_i = sigmoid of a linear score; monotone in each feature."""
    W = np.array([[-0.05, 0.03, 0.02, 0.01, 0.02, -0.02, 0.0, 0.01, -0.5],
                  [-0.04, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.02, -0.8],
                  [-0.03, 0.01, 0.01, 0.02, 0.01, -0.01, -0.02, 0.02, 0.3],
                  [-0.05, 0.01, 0.01, 0.02, 0.01, -0.01, -0.01, 0.03, 0.2]])
    b = np.array([2.0, 1.5, 1.0, 1.2])

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return 1 / (1 + np.exp(-(X @ self.W.T * 1.0 + self.b)))


def test_exact_shapley_efficiency_and_symmetry():
    from ebe.assurer.explain import ExactShapley
    rng = np.random.default_rng(1)
    bg = rng.uniform(0, 100, (20, 9))
    bg[:, 8] = rng.integers(0, 2, 20)
    m = _ToyModels()
    E = ExactShapley(m.predict_proba, bg)
    x = [70, 30, 40, 50, 60, 20, 30, 40, 1]
    phi, full = E.values(x)
    assert np.allclose(full, m.predict_proba(x)[0])
    assert np.allclose(phi.sum(1), full - E.base, atol=1e-9)
    # a feature with zero weight for requirement 1 (image resolution) gets ~zero attribution
    assert abs(phi[1, 1]) < 1e-9


def test_plan_counterfactual_meets_tau_and_is_nearest_on_grid():
    from ebe.assurer.counterfactual import PlanCounterfactual
    m = _ToyModels()
    pcf = PlanCounterfactual(m.predict_proba, grid_step=10, refine_step=0)
    of = [80, 20, 40, 60, 0]
    plan = [90, 10, 10, 10]
    r = pcf.search(of, plan, tau=0.8)
    assert r["found"]
    assert min(r["p_after"].values()) >= 0.8
    g = np.arange(0, 101, 10.0)
    best = min((np.abs(np.array(c) - plan).sum() for c in itertools.product(g, g, g, g)
                if m.predict_proba(list(c) + of)[0].min() >= 0.8))
    assert np.isclose(r["l1_distance"], best / 400)


def test_assurer_decisions_and_independence():
    import inspect
    from ebe.assurer.artifact import ACCEPT, FALLBACK, REPAIR, Assurer
    m = _ToyModels()
    rng = np.random.default_rng(2)
    bg = rng.uniform(0, 100, (10, 9))
    A = Assurer(m, bg, [5, 100, 100, 100], tau=0.8)
    # the decision API takes only numbers: no rationale / claims parameter
    params = set(inspect.signature(A.assess).parameters)
    assert not params & {"rationale", "claims", "plan_text", "expected_effects"}
    of = [80, 20, 40, 60, 0]
    assert A.assess(of, [10, 90, 90, 90])["decision"] == ACCEPT
    a = A.assess(of, [95, 5, 5, 5])
    assert a["decision"] in (REPAIR, FALLBACK)
    if a["decision"] == REPAIR:
        assert a["p_executed"] and min(a["p_executed"].values()) >= 0.8
    assert "guarantee" not in a["statement"].replace("not a guarantee", "")
    v = A.decide_variants(of, [95, 5, 5, 5], a, rhos=[0.05], taus=[0.7, 0.9])
    assert v["C-CF"]["decision"] in (ACCEPT, FALLBACK)
    assert set(v) >= {"C", "C-CF", "C+R0.05", "C@tau0.7", "C@tau0.9"}


def test_risk_margin_detects_fragile_plan():
    from ebe.assurer.counterfactual import risk_margin
    m = _ToyModels()
    r = risk_margin(m.predict_proba, [10, 90, 90, 90], [80, 20, 40, 60, 0], tau=0.8)
    assert 0.0 <= r["margin"] <= 1.0


# ---------------------------------------------------------------- planner / baseline B
def test_parse_and_validate_plan():
    from ebe.planner.llm_client import parse_json, validate_plan
    d = parse_json('```json\n{"rationale": "x", "cruise_speed": 120, "image_resolution": 50, '
                   '"illuminance": 10, "controls_responsiveness": -3, "expected_effects": []}\n```')
    v = validate_plan(d)
    assert v["cruise_speed"] == 100 and v["controls_responsiveness"] == 0
    assert set(v["clamped"]) == {"cruise_speed", "controls_responsiveness"}


def test_selfcheck_loop_with_mock():
    from ebe.baselines.selfcheck import run_selfcheck
    from ebe.planner.llm_client import MockLLM
    s = {"situation_id": "x", "of": [50, 20, 30, 40, 0], "cf_current": [80, 20, 20, 20], "violated": ["R2"]}
    plan = {"rationale": "r", "cruise_speed": 60, "image_resolution": 50, "illuminance": 50,
            "controls_responsiveness": 50, "expected_effects": []}
    r = run_selfcheck(MockLLM(), s, plan, [5, 100, 100, 100], seed=3, max_revisions=2)
    assert r["decision"] in ("ACCEPT", "REVISED", "FALLBACK")
    assert 1 <= r["llm_calls"] <= 5
    assert len(r["executed_cf"]) == 4


def test_prompts_do_not_leak_data_or_thresholds_of_oracle():
    from ebe.planner.prompts import planner_messages
    s = {"of": [50, 20, 30, 40, 0], "cf_current": [80, 20, 20, 20], "violated": ["R2"]}
    text = " ".join(m["content"] for m in planner_messages(s))
    for leak in ("S0", "HDI", "dataset", "0.15", "classifier", "SHAP"):
        assert leak not in text


def test_quality_distance():
    from ebe.data import quality_distance
    assert quality_distance(IDEAL_CF) == 0
    assert np.isclose(quality_distance([0, 100, 100, 100]), 1.0)


def test_run_lock_blocks_second_runner(tmp_path):
    from ebe.config import load_config
    from ebe.runner import Run
    cfg = load_config(None, results_dir=str(tmp_path), run_id="locktest")
    r1 = Run(cfg)
    r1.acquire_lock()
    with pytest.raises(SystemExit):
        Run(cfg).acquire_lock()            # same live pid holds the lock
    (tmp_path / "locktest" / ".lock").write_text("999999")   # stale lock is taken over
    Run(cfg).acquire_lock()


# ---------------------------------------------------------------- framework steps 1-5
def test_change_attribution_is_exact_and_ignores_unchanged_parameters():
    from ebe.assurer.explain import baseline_shapley
    m = _ToyModels()
    of = [60, 30, 40, 50, 1]
    cur, plan = [80, 20, 20, 20], [40, 60, 20, 70]          # illuminance unchanged
    phi, p0, p1 = baseline_shapley(m.predict_proba, plan + of, cur + of)
    assert np.allclose(p0, m.predict_proba(cur + of)[0]) and np.allclose(p1, m.predict_proba(plan + of)[0])
    assert np.allclose(phi.sum(1), p1 - p0, atol=1e-12)
    assert np.allclose(phi[:, 2], 0.0)


def test_toward_safe_and_most_efficient_rules():
    from ebe.assurer.counterfactual import PlanCounterfactual, _qd
    m = _ToyModels()
    pcf = PlanCounterfactual(m.predict_proba, grid_step=10, refine_step=0)
    of, plan, safe = [80, 20, 40, 60, 0], [95, 5, 5, 5], [5, 100, 100, 100]
    r = pcf.toward(of, plan, safe, tau=0.8, step=0.05)
    assert r["found"] and min(r["p_after"].values()) >= 0.8
    expected = (1 - r["alpha"]) * np.array(plan) + r["alpha"] * np.array(safe)
    assert np.allclose(r["cf"], expected, atol=0.01)                  # on the segment
    prev = (1 - r["alpha"] + 0.05) * np.array(plan) + (r["alpha"] - 0.05) * np.array(safe)
    assert r["alpha"] <= 0.05 + 1e-9 or m.predict_proba(list(prev) + of)[0].min() < 0.8   # first such point
    e = pcf.most_efficient(of, tau=0.8)
    G = pcf.grid
    ok = m.predict_proba(np.hstack([G, np.repeat(np.array(of, float)[None], len(G), 0)])).min(1) >= 0.8
    assert e["found"] and np.isclose(_qd(np.array([e["cf"]]))[0], _qd(G[ok]).min())


def test_operational_constraints_are_checked_and_respected():
    from ebe.assurer.artifact import Assurer
    from ebe.assurer.framework import OperationalConstraints
    oc = OperationalConstraints([{"name": "low battery", "when": {"power": [0, 30]},
                                  "bounds": {"illuminance": [0, 60]}}])
    assert oc.active([20, 0, 0, 0, 0]) and not oc.active([50, 0, 0, 0, 0])
    assert list(oc.mask(np.array([[50, 50, 70, 50], [50, 50, 60, 50]]), [20, 0, 0, 0, 0])) == [False, True]
    m = _ToyModels()
    bg = np.random.default_rng(0).uniform(0, 100, (10, 9))
    A = Assurer(m, bg, [5, 100, 100, 100], tau=0.8, operational=oc)
    of = [20, 20, 40, 60, 0]
    a = A.assess(of, [10, 90, 90, 90])                 # meets tau but violates the bound
    assert a["decision"] != "ACCEPT" and any("low battery" in f for f in a["constraints_plan"]["failed"])
    if a["decision"] == "REPAIR":
        assert a["executed_cf_list"][2] <= 60 + 1e-9


def test_artifact_has_the_five_steps_and_side_effects():
    from ebe.assurer.artifact import Assurer
    from ebe.assurer.framework import side_effect_check
    m = _ToyModels()
    bg = np.random.default_rng(3).uniform(0, 100, (10, 9))
    A = Assurer(m, bg, [5, 100, 100, 100], tau=0.8)
    of, cur, plan = [80, 20, 40, 60, 0], [50, 50, 50, 50], [95, 5, 5, 5]
    a = A.assess(of, plan, cf_current=cur)
    c = a["consequences"]
    for rid in ("R1", "R2", "R3", "R4"):                 # step 1: delta = sum of step-2 contributions
        assert np.isclose(c["delta_p"][rid], sum(c["attribution"][rid].values()), atol=2e-4)
    assert set(a["alternatives"]) == {"toward_safe", "nearest", "efficient", "safe_mode"}
    assert a["constraints_plan"]["ok"] is (a["decision"] == "ACCEPT")
    assert a["selected"] in ("plan", "toward_safe", "safe_mode")
    speed = next(ch for ch in c["changes"] if ch["feature"] == "cruise_speed")
    assert speed["change"] == "increase" and "mission speed" not in speed["undesirable"]
    und = [(ch["feature"], u) for ch in c["changes"] for u in ch["undesirable"]]
    assert ("image_resolution", "energy use") not in und          # lowering resolution saves energy
    claims = [{"feature": f, "change": "x", "attribute": u, "effect": "worsen"} for f, u in und[:1]]
    se = side_effect_check(c, claims)
    assert se["n_undesirable"] == len(und) and se["n_acknowledged"] == min(1, len(und))
    v = A.decide_variants(of, plan, a)
    assert {"C", "C-CF", "C-NEAR", "C-EFF"} <= set(v)


def test_rationale_check_handles_requirements_and_efficiency_claims():
    from ebe.assurer.artifact import Assurer
    m = _ToyModels()
    A = Assurer(m, np.random.default_rng(4).uniform(0, 100, (10, 9)), [5, 100, 100, 100])
    of, cur, plan = [80, 20, 40, 60, 0], [80, 20, 20, 20], [40, 20, 20, 20]
    rc = A.rationale_check(of, cur, plan, [
        {"feature": "cruise_speed", "change": "decrease", "attribute": "mission speed", "effect": "worsen"},
        {"feature": "cruise_speed", "change": "decrease", "attribute": "energy use", "effect": "improve"},
        {"feature": "cruise_speed", "change": "decrease", "requirement": "R1", "effect": "improve"},
        {"feature": "warp_drive", "change": "increase", "attribute": "R1", "effect": "improve"}])
    assert rc[0]["consistent"] is True
    assert rc[1]["checkable"] is False
    assert rc[2]["valid"] and rc[2]["model_effect"] == "improve" and rc[2]["consistent"]
    assert rc[3]["valid"] is False


def test_validate_plan_accepts_old_and_new_claim_fields():
    from ebe.planner.llm_client import validate_plan
    base = {"rationale": "", "cruise_speed": 1, "image_resolution": 2, "illuminance": 3, "controls_responsiveness": 4}
    v = validate_plan({**base, "expected_effects": [
        {"feature": "illuminance", "change": "increase", "attribute": "energy use", "effect": "worsen"},
        {"feature": "illuminance", "change": "increase", "requirement": "R1", "effect": "improve"}]})
    assert [e["attribute"] for e in v["expected_effects"]] == ["energy use", "R1"]


def test_true_attribution_matches_analytic_margins():
    from ebe.analysis.consequences import true_attribution
    from ebe.oracle.analytic import get_analytic
    A = get_analytic()
    of, cur, plan = [60, 70, 40, 30, 0], [80, 20, 20, 20], [30, 80, 60, 70]
    phi = true_attribution(A, cur, plan, of)
    diff = np.array(A.margins(plan + of)) - np.array(A.margins(cur + of))
    assert np.allclose(phi.sum(1), diff, atol=1e-9)
