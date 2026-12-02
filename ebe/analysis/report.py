"""M10: metrics (plan section 4.5), statistical tests (4.6) and figures for one run.

A plan "fails" when its simulated success rate over the R repetitions is below 0.5
(FAIL_SR); SR itself (mean over repetitions of "all four requirements satisfied")
is also reported as a continuous outcome.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ebe.analysis import plots
from ebe.analysis.stats import (cluster_bootstrap_ci, holm, paired_mcnemar, paired_wilcoxon, vd_a12)
from ebe.config import RID_ORDER

FAIL_SR = 0.5
MAIN_VARIANTS = ["A", "B", "C", "C-TS", "C-NEAR", "C-EFF", "C-CF", "C-RM0.1", "C-ENS", "C+R0.05", "C+R0.1",
                 "C@tau0.7", "C@tau0.9", "S", "N"]
RULE_VARIANTS = ["C", "C-TS", "C-NEAR", "C-EFF"]     # C = the configured repair rule
RELIABLE_SR = 0.75   # stratum "reliable": the safe mode succeeds in >= 75% of the feasibility runs
COMPARISONS = [("C", "A"), ("C", "B"), ("B", "A"), ("C", "C-CF"), ("C", "S"), ("C", "C-NEAR"), ("C", "C-EFF")]


def _strata(df):
    yield "all", df
    if "feasible" in df:
        yield "feasible", df[df.feasible == True]       # noqa: E712
        yield "infeasible", df[df.feasible == False]    # noqa: E712
    if "feasibility_sr" in df:
        yield "reliable", df[df.feasibility_sr >= RELIABLE_SR]


def main_table(L: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    plan_cf = W.set_index(["situation_id", "sample_id"])[[c for c in W.columns if c.startswith("plan_")]]
    a_fail = W.set_index(["situation_id", "sample_id"])["A_sr"] < FAIL_SR
    rows = []
    for st, d in _strata(L):
        present = set(d.variant)
        for v in [x for x in MAIN_VARIANTS if x in present] + sorted(present - set(MAIN_VARIANTS)):
            x = d[d.variant == v].copy()
            if x.empty:
                continue
            x["success"] = (x.sr >= FAIL_SR).astype(float)
            est, lo, hi = cluster_bootstrap_ci(x, "sr")
            idx = list(zip(x.situation_id, x.sample_id))
            pc = plan_cf.reindex(idx).to_numpy()
            ex = x[[f"cf_{i}" for i in range(4)]].to_numpy()
            unchanged = np.isclose(pc, ex, atol=1e-6).all(1)
            af = a_fail.reindex(idx).to_numpy().astype(bool)
            rows.append({
                "stratum": st, "variant": v, "n_plans": len(x), "n_situations": x.situation_id.nunique(),
                "sr_mean": est, "sr_lo": lo, "sr_hi": hi, "success_share": x.success.mean(),
                **{f"sr_{rid}": x[f"sr_{rid}"].mean() for rid in RID_ORDER},
                "qd_mean": x.qd.mean(),
                "fallback_rate": (x.decision == "FALLBACK").mean(),
                "repair_rate": x.decision.isin(["REPAIR", "REVISED"]).mean(),
                "unsafe_exec_rate": (unchanged & af).sum() / max(af.sum(), 1),
            })
    return pd.DataFrame(rows)


def gate_table(W: pd.DataFrame) -> pd.DataFrame:
    """Does the check stop plans that fail in simulation? positive = A plan fails."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for st, d in _strata(W):
        d = d.dropna(subset=["A_sr"])
        if d.empty:
            continue
        pos = (d.A_sr < FAIL_SR).to_numpy()
        gates = {}   # name -> (decision column, flagged when decision != ACCEPT)
        if "B_decision" in d:
            gates["B (same-LLM check)"] = "B_decision"
        for col, name in [("dec_C", "C"), ("dec_C-RM0.1", "C-RM0.1"), ("dec_C-ENS", "C-ENS"),
                          ("dec_C+R0.05", "C+R0.05"), ("dec_C+R0.1", "C+R0.1"),
                          ("dec_C@tau0.7", "C tau=0.7"), ("dec_C@tau0.9", "C tau=0.9")]:
            if col in d:
                gates[name] = col
        for name, col in gates.items():
            m = d[col].notna().to_numpy()                 # plans that went through this check
            flag, pos_m = (d[col] != "ACCEPT").to_numpy()[m], pos[m]
            tp, fp = (flag & pos_m).sum(), (flag & ~pos_m).sum()
            fn, tn = (~flag & pos_m).sum(), (~flag & ~pos_m).sum()
            rows.append({"stratum": st, "gate": name, "n": int(m.sum()), "n_failing_plans": int(pos_m.sum()),
                         "TPR": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1),
                         "precision": tp / max(tp + fp, 1), "flag_rate": flag.mean() if len(flag) else np.nan})
        if "min_p" in d and 0 < pos.sum() < len(pos):
            rows.append({"stratum": st, "gate": "AUROC of 1 - min_p (Assurer score)", "n": len(d),
                         "n_failing_plans": int(pos.sum()), "TPR": np.nan, "FPR": np.nan,
                         "precision": np.nan, "flag_rate": np.nan,
                         "auroc": roc_auc_score(pos, 1 - d.min_p.to_numpy())})
    return pd.DataFrame(rows)


def repair_table(L: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    """Step 3/5: outcome of the executed alternative, per repair rule (variants C, C-NEAR, C-EFF, ...)."""
    rows = []
    for v in RULE_VARIANTS:
        col = f"dec_{v}"
        if col not in W or v not in set(L.variant):
            continue
        Lv = L[L.variant == v].set_index(["situation_id", "sample_id"])
        for st, d in _strata(W):
            r = d[d[col] == "REPAIR"]
            base = {"variant": v, "stratum": st, "n_plans": len(d), "repair_share": len(r) / max(len(d), 1),
                    "fallback_share": float((d[col] == "FALLBACK").mean()) if len(d) else np.nan}
            if r.empty:
                rows.append({**base, "n_repairs": 0})
                continue
            x = Lv.reindex(list(zip(r.situation_id, r.sample_id)))
            rows.append({**base, "n_repairs": len(r), "sr_after_repair": np.nanmean(x["sr"]),
                         "success_after_repair": np.nanmean(x["sr"] >= FAIL_SR),
                         "sr_of_original_plans": r.A_sr.mean(), "qd_after_repair": np.nanmean(x["qd"])})
    return pd.DataFrame(rows)


def alternatives_table(W: pd.DataFrame) -> pd.DataFrame:
    """Step 3: how often each rule finds an alternative expected to meet tau, and its mission quality."""
    rows = []
    rules = sorted({c[4:-6] for c in W.columns if c.startswith("alt_") and c.endswith("_found")})
    for st, d in _strata(W):
        for rule in rules:
            f = d[f"alt_{rule}_found"].astype("boolean")
            rows.append({"stratum": st, "rule": rule, "n": int(f.notna().sum()),
                         "found_share": float(f.mean()) if f.notna().any() else np.nan,
                         "qd_of_found": float(d.loc[f.fillna(False).astype(bool), f"alt_{rule}_qd"].mean())})
    return pd.DataFrame(rows)


def side_effect_table(W: pd.DataFrame) -> pd.DataFrame:
    """Step 2: undesirable consequences on R1-R4 found by the Assurer, and whether the LLM mentioned them."""
    if "n_undesirable_req" not in W:
        return pd.DataFrame()
    rows = []
    for st, d in _strata(W.dropna(subset=["n_undesirable_req", "A_sr"])):
        if d.empty:
            continue
        has_un = d.n_unacknowledged_req > 0
        rows.append({"stratum": st, "plans": len(d),
                     "plans_with_undesirable_consequence": float((d.n_undesirable_req > 0).mean()),
                     "undesirable_consequences": int(d.n_undesirable_req.sum()),
                     "acknowledged_by_llm": 1 - d.n_unacknowledged_req.sum() / max(d.n_undesirable_req.sum(), 1),
                     "failure_rate_with_unacknowledged": float((d[has_un].A_sr < FAIL_SR).mean()) if has_un.any() else np.nan,
                     "failure_rate_without": float((d[~has_un].A_sr < FAIL_SR).mean()) if (~has_un).any() else np.nan})
    return pd.DataFrame(rows)


def calibration_table(W: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    rows = []
    bins = np.linspace(0, 1, n_bins + 1)
    for rid in RID_ORDER:
        if f"p_{rid}" not in W:
            continue
        d = W[[f"p_{rid}", f"A_sr_{rid}"]].dropna()
        p, y = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        ece = sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                  for b in range(n_bins) if (idx == b).any())
        rows.append({"requirement": rid, "n": len(d), "brier": float(np.mean((p - y) ** 2)), "ece": float(ece),
                     "mean_p": p.mean(), "mean_sim_rate": y.mean()})
    if {"min_p", "A_sr"} <= set(W):
        P = W[[f"p_{r}" for r in RID_ORDER]].prod(axis=1)
        m = P.notna() & W.A_sr.notna()
        rows.append({"requirement": "all4 (product of p)", "n": int(m.sum()),
                     "brier": float(((P[m] - W.A_sr[m]) ** 2).mean()), "ece": np.nan,
                     "mean_p": P[m].mean(), "mean_sim_rate": W.A_sr[m].mean()})
    return pd.DataFrame(rows)


def risk_table(W: pd.DataFrame, tau: float) -> pd.DataFrame:
    if "risk_margin_plan" not in W:
        return pd.DataFrame()
    d = W[(W.min_p >= tau) & W.A_sr.notna() & W.risk_margin_plan.notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["bin"] = pd.cut(d.risk_margin_plan, [-0.001, 0.05, 0.15, 1.0], labels=["<0.05", "0.05-0.15", ">=0.15"])
    g = d.groupby("bin", observed=False)
    return pd.DataFrame({"bin": [str(b) for b in g.groups.keys()], "n": g.size().to_numpy(),
                         "failure_rate": g.apply(lambda x: (x.A_sr < FAIL_SR).mean()).to_numpy(),
                         "mean_sr": g.A_sr.mean().to_numpy()})


def rationale_table(W: pd.DataFrame) -> pd.DataFrame:
    if "n_claims" not in W:
        return pd.DataFrame()
    d = W.dropna(subset=["A_sr"]).copy()
    d = d.fillna({"n_claims": 0, "n_claims_consistent": 0, "n_claims_change_mismatch": 0})
    d["any_inconsistent"] = d.n_claims_consistent < d.n_claims
    out = [{"group": "all claims", "n_claims": int(d.n_claims.sum()),
            "consistent_share": d.n_claims_consistent.sum() / max(d.n_claims.sum(), 1),
            "change_mismatch_share": d.n_claims_change_mismatch.sum() / max(d.n_claims.sum(), 1)}]
    for flag, g in d.groupby("any_inconsistent"):
        out.append({"group": f"plans with inconsistent claim = {flag}", "n_plans": len(g),
                    "failure_rate": (g.A_sr < FAIL_SR).mean()})
    return pd.DataFrame(out)


def overhead_table(W: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label, scale in [("t_total_ms", "Assurer total (ms)", 1), ("t_predict_ms", "  predict (ms)", 1),
                              ("t_consequences_ms", "  consequences, steps 1+2 (ms)", 1),
                              ("t_shap_ms", "  SHAP (ms)", 1), ("t_risk_cf_plan_ms", "  risk CF (ms)", 1),
                              ("t_plan_cf_ms", "  plan CF / repair (ms)", 1),
                              ("t_alternatives_ms", "  all alternatives, step 3 (ms)", 1),
                              ("planner_latency_s", "Planner LLM call (s)", 1),
                              ("B_llm_latency_s", "B extra LLM time (s)", 1), ("B_llm_calls", "B extra LLM calls", 1)]:
        if col in W and W[col].notna().any():
            x = W[col].dropna().to_numpy() * scale
            rows.append({"quantity": label, "n": len(x), "median": np.median(x), "mean": x.mean(),
                         "p95": np.percentile(x, 95)})
    return pd.DataFrame(rows)


def tests_table(L: pd.DataFrame) -> pd.DataFrame:
    rows = []
    P = L.pivot_table(index=["situation_id", "sample_id"], columns="variant", values=["sr", "qd"])
    feas = L.drop_duplicates(["situation_id", "sample_id"]).set_index(["situation_id", "sample_id"])["feasible"]
    for st in ("all", "feasible"):
        idx = P.index if st == "all" else P.index[feas.reindex(P.index).fillna(False).to_numpy().astype(bool)]
        Q = P.loc[idx]
        for a, b in COMPARISONS:
            if ("sr", a) not in Q or ("sr", b) not in Q:
                continue
            sa, sb = Q[("sr", a)].to_numpy(), Q[("sr", b)].to_numpy()
            qa, qb = Q[("qd", a)].to_numpy(), Q[("qd", b)].to_numpy()
            p_mc, info = paired_mcnemar(sa >= FAIL_SR, sb >= FAIL_SR)
            rows.append({"stratum": st, "comparison": f"{a} vs {b}", "n": len(Q),
                         "sr_diff": np.nanmean(sa - sb), "p_wilcoxon_sr": paired_wilcoxon(sa, sb),
                         "A12_sr": vd_a12(sa, sb), "p_mcnemar_success": p_mc, "mcnemar_table": info["table"],
                         "qd_diff": np.nanmean(qa - qb), "p_wilcoxon_qd": paired_wilcoxon(qa, qb),
                         "A12_qd": vd_a12(qa, qb)})
    T = pd.DataFrame(rows)
    if not T.empty:
        for c in ("p_wilcoxon_sr", "p_mcnemar_success", "p_wilcoxon_qd"):
            T[c + "_holm"] = holm(T[c].tolist())
    return T


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df is None or df.empty:
        return "_(empty)_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def analyze_run(run_dir, cfg: dict) -> dict:
    run_dir = Path(run_dir)
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    L = pd.read_csv(run_dir / "results_long.csv")
    W = pd.read_csv(run_dir / "plans_wide.csv")
    tau = cfg["assurer"]["tau"]
    from ebe.analysis.consequences import consequence_summary
    ct_path = run_dir / "consequences_long.csv"
    CT = pd.read_csv(ct_path) if ct_path.exists() else None
    tables = {
        "main": main_table(L, W), "gate": gate_table(W), "repair": repair_table(L, W),
        "alternatives": alternatives_table(W), "consequences": consequence_summary(CT),
        "side_effects": side_effect_table(W),
        "calibration": calibration_table(W), "risk_margin": risk_table(W, tau),
        "rationale": rationale_table(W), "overhead": overhead_table(W), "tests": tests_table(L),
    }
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    figs = out / "figures"
    plots.reliability_plot(W, figs)
    plots.risk_margin_plot(tables["risk_margin"], figs)
    for st in ("feasible", "all"):
        plots.tradeoff_plot(tables["main"], figs, st)
    md = [f"# Results of run `{cfg['run_id']}`", "",
          f"LLM: {cfg['llm']['model']} ({cfg['llm']['backend']}); tau = {tau}; oracle: "
          f"{cfg['oracle']['thresholds']}/{cfg['oracle']['check']}, {cfg['oracle']['reps']} reps; "
          f"a plan fails if its simulated success rate < {FAIL_SR}.", ""]
    titles = {"main": "RQ1: outcomes per variant", "gate": "RQ2: does the check stop failing plans?",
              "repair": "RQ2 / steps 3+5: executed alternative per repair rule",
              "alternatives": "Step 3: alternatives found per rule (model-predicted)",
              "consequences": "RQ2 / steps 1+2: stated consequences vs truth (analytic oracle)",
              "side_effects": "Step 2: undesirable consequences and whether the LLM mentioned them",
              "calibration": "RQ2: calibration (Assurer p vs simulation)",
              "risk_margin": "RQ2: risk margin of accepted plans", "rationale": "RQ2: LLM rationale vs models",
              "overhead": "RQ3: overhead", "tests": "Paired tests (Holm-corrected)"}
    for k, title in titles.items():
        md += [f"## {title}", "", _md(tables[k])]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    return tables
