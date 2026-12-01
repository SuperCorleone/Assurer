"""Step 0: verify the oracle against dataset5000 before anything else.

Questions answered
  Q1  Which threshold set (v1 unsuffixed / v2 / v3) generated the labels?
  Q2  Is the label <-> constraint mapping req_0..3 = missclassification, contact, crash, safe?
  Q3  How noisy is the simulator (test-retest agreement) and how long does one run take?
  Q4  How often is the most conservative configuration successful (feasibility)?

Usage
  python -m ebe.oracle.step0 --n 300 --reps 2 --workers 10 --out results/step0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from ebe.config import FEATURES, OF, REQ_COLS, default_workers, load_config
from ebe.oracle.analytic import MAX_SAFETY_CF, get_analytic
from ebe.oracle.constraints import CONSTRAINT_SETS, VERSIONS, check_points, margin_to_bounds
from ebe.oracle.mdp_oracle import evaluate, success_table


def analytic_part(df: pd.DataFrame) -> dict:
    A = get_analytic()
    Y = df[REQ_COLS].astype(int).values
    P = [A.probabilities(x) for x in df[FEATURES].values.tolist()]
    out = {"n_rows": len(df), "label_rate": Y.mean(0).round(4).tolist(), "versions": {}}
    for ver, cons in CONSTRAINT_SETS.items():
        S = np.array([[check_points(p, c) for c in cons] for p in P]).astype(int)
        M = [[float((S[:, j] == Y[:, i]).mean()) for j in range(4)] for i in range(4)]
        out["versions"][ver] = {
            "accuracy": (S == Y).mean(0).round(4).tolist(),
            "pred_rate": S.mean(0).round(4).tolist(),
            "agreement_matrix_label_x_constraint": np.round(M, 4).tolist(),
        }
    # how label rate depends on the (v1) margin of the true probabilities
    Mg = np.array([[margin_to_bounds(p, c) for c in CONSTRAINT_SETS["v1"]] for p in P])
    bins = [-1, -0.1, -0.05, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.05, 1]
    tab = {}
    for i, col in enumerate(REQ_COLS):
        g = pd.DataFrame({"m": pd.cut(Mg[:, i], bins), "y": Y[:, i]}).groupby("m", observed=False)["y"]
        tab[col] = {str(k): [round(float(v["mean"]), 3) if v["size"] else None, int(v["size"])]
                    for k, v in g.agg(["mean", "size"]).iterrows()}
    out["label_rate_by_v1_margin"] = tab
    return out


def simulation_part(df: pd.DataFrame, n: int, reps: int, workers: int, cache: Path,
                    n_steps: int, seed: int) -> dict:
    rows = df.sample(n=min(n, len(df)), random_state=seed)
    X = rows[FEATURES].values.tolist()
    Y = rows[REQ_COLS].astype(int).values
    recs = evaluate(X, reps=reps, workers=workers, cache_path=cache, n_steps=n_steps)
    secs = np.array([r["seconds"] for r in recs if r.get("ok")])
    out = {"n_rows": len(rows), "reps": reps, "n_steps": n_steps,
           "seconds": {"mean": float(secs.mean()), "median": float(np.median(secs)),
                       "p95": float(np.percentile(secs, 95)), "n": int(len(secs))},
           "n_failed": int(sum(not r.get("ok") for r in recs)), "checks": {}}
    for check in ("hdi", "expected", "true"):
        for ver in VERSIONS:
            S = success_table(X, recs, reps, ver, check)          # (N, reps, 4)
            acc = np.nanmean(S == Y[:, None, :], axis=(0, 1))
            s0 = S[:, 0, :]
            kappa = [float(cohen_kappa_score(Y[:, j], s0[:, j])) if len(set(s0[:, j])) > 1 else 0.0
                     for j in range(4)]
            d = {"accuracy": np.round(acc, 4).tolist(), "kappa_rep0": np.round(kappa, 3).tolist(),
                 "pred_rate": np.round(np.nanmean(S, axis=(0, 1)), 4).tolist(),
                 "label_rate": np.round(Y.mean(0), 4).tolist(),
                 "all4_pred_rate": float(np.nanmean(S.min(axis=2))),
                 "all4_label_rate": float(Y.min(axis=1).mean())}
            if reps >= 2:
                d["test_retest_agreement"] = np.round(np.nanmean(S[:, 0, :] == S[:, 1, :], axis=0), 4).tolist()
            out["checks"][f"{check}/{ver}"] = d
    return out


def feasibility_part(df: pd.DataFrame, n: int, reps: int, workers: int, cache: Path,
                     n_steps: int, seed: int, version: str = "v1") -> dict:
    rows = df.sample(n=min(n, len(df)), random_state=seed + 1)
    out = {}
    for name, cf in {"max_safety_[0,100,100,100]": MAX_SAFETY_CF,
                     "safe_mode_[5,100,100,100]": [5.0, 100.0, 100.0, 100.0]}.items():
        X = [cf + list(of) for of in rows[OF].values.tolist()]
        recs = evaluate(X, reps=reps, workers=workers, cache_path=cache, n_steps=n_steps)
        S = success_table(X, recs, reps, version, "hdi")
        all4 = S.min(axis=2)                                  # (N, reps)
        out[name] = {"sr_mean": float(np.nanmean(all4)),
                     "share_sr_ge_0.5": float((np.nanmean(all4, axis=1) >= 0.5).mean()),
                     "per_req_rate": np.round(np.nanmean(S, axis=(0, 1)), 4).tolist(),
                     "n": len(rows)}
    return out


def to_markdown(rep: dict) -> str:
    L = ["# Step 0 report: oracle verification", ""]
    a = rep["analytic"]
    L += ["## A. Analytic check on all rows (true transition probabilities vs. bounds)", "",
          f"Rows: {a['n_rows']}. Label satisfaction rate req_0..3: {a['label_rate']}", "",
          "| thresholds | accuracy req_0..3 | predicted rate |", "|---|---|---|"]
    for v, d in a["versions"].items():
        L.append(f"| {v} | {d['accuracy']} | {d['pred_rate']} |")
    L += ["", "Agreement matrix for v1 (rows: label req_i, columns: constraint j; "
              "j = missclassification, contact, crash, safe):", ""]
    for i, row in enumerate(a["versions"]["v1"]["agreement_matrix_label_x_constraint"]):
        L.append(f"- req_{i}: {row}")
    if "simulation" in rep:
        s = rep["simulation"]
        L += ["", "## B. Re-simulation of dataset rows", "",
              f"Rows: {s['n_rows']}, reps: {s['reps']}, steps: {s['n_steps']}, failed: {s['n_failed']}. "
              f"Seconds per simulation: mean {s['seconds']['mean']:.2f}, median {s['seconds']['median']:.2f}, "
              f"p95 {s['seconds']['p95']:.2f}.", "",
              "| check/thresholds | accuracy req_0..3 | kappa (rep 0) | pred rate | label rate | test-retest |",
              "|---|---|---|---|---|---|"]
        for k, d in s["checks"].items():
            L.append(f"| {k} | {d['accuracy']} | {d['kappa_rep0']} | {d['pred_rate']} | {d['label_rate']} | "
                     f"{d.get('test_retest_agreement', '-')} |")
    if "feasibility" in rep:
        L += ["", "## C. Conservative configurations (simulator, hdi/v1)", ""]
        for k, d in rep["feasibility"].items():
            L.append(f"- {k}: mean all-4 success {d['sr_mean']:.3f}; share of environments with "
                     f"success rate >= 0.5: {d['share_sr_ge_0.5']:.3f}; per requirement {d['per_req_rate']} (n={d['n']})")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--n-feas", type=int, default=200)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--n-steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-sim", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    out = Path(a.out or Path(cfg["results_dir"]) / "step0")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg["dataset"])
    rep = {"analytic": analytic_part(df)}
    if not a.skip_sim:
        cache = out / "oracle_cache.jsonl"
        rep["simulation"] = simulation_part(df, a.n, a.reps, a.workers, cache, a.n_steps, a.seed)
        rep["feasibility"] = feasibility_part(df, a.n_feas, a.reps, a.workers, cache, a.n_steps, a.seed)
    (out / "step0_report.json").write_text(json.dumps(rep, indent=1))
    (out / "step0_report.md").write_text(to_markdown(rep))
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
