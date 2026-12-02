"""M9: experiment runner (config-driven, resumable, every stage re-runnable).

    python -m ebe.runner --config configs/pilot.yaml                 # all stages
    python -m ebe.runner --config configs/pilot.yaml --stages plan   # one stage
    python -m ebe.runner --config configs/smoke.yaml --llm mock      # wiring test without GPU

    python -m ebe.runner --config configs/pilot.yaml --run-id pilot_fw --reuse-from pilot \
        --stages models,assure,decisions,oracle,merge,analyze      # re-assess the same LLM plans

Stages (outputs in <results_dir>/<run_id>/):
  models      M3: requirement models (+ test metrics)        models.pkl, models_report.json
              (assurer.train_labels=simulator: labels re-simulated first, labels_simulator.csv)
  situations  M1: candidate pool, simulator feasibility, pick situations.jsonl, feasibility_pool.jsonl
  plan        M7: k LLM plans per situation (cached)          plans.jsonl
  selfcheck   M8: variant B (same-LLM check + revisions)      selfcheck.jsonl
  assure      M4-M6: artifacts + decisions of C variants      artifacts.jsonl
  decisions   executed configuration per (plan, variant)      decisions.jsonl
  oracle      M2a: simulate every unique executed config      <results_dir>/oracle_cache.jsonl
  merge       wide tables                                     results_long.csv, plans_wide.csv,
              consequences_long.csv (Assurer / LLM / true effect of every changed parameter)
  analyze     M10: metrics, tests, figures                    analysis/
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ebe.config import CF, CF_KEYS, FEATURES, OF, REQ_COLS, RIDS, load_config, run_dir
from ebe.data import (candidate_situations, load_dataset, quality_distance, split,
                      stratified_pick)
from ebe.utils import append_jsonl, read_jsonl, stable_int, write_jsonl

STAGES = ["models", "situations", "plan", "selfcheck", "assure", "decisions", "oracle", "merge", "analyze"]
VARIANT_ORDER = ["A", "B", "C", "C-CF", "S", "N"]


def _rel(path) -> str:
    """Path relative to the repository root when possible (keeps user names out of logs/configs)."""
    from ebe.config import CODE_DIR
    try:
        return str(Path(path).resolve().relative_to(CODE_DIR))
    except (ValueError, TypeError):
        return str(path)


def _portable(cfg: dict) -> dict:
    import copy
    c = copy.deepcopy(cfg)
    for keys in (("results_dir",), ("dataset",), ("oracle", "cache"), ("llm", "cache")):
        d = c
        for k in keys[:-1]:
            d = d.get(k, {})
        if d.get(keys[-1]):
            d[keys[-1]] = _rel(d[keys[-1]])
    return c


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class Run:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dir = run_dir(cfg)
        self.p = {n: self.dir / f"{n}.jsonl" for n in
                  ("situations", "feasibility_pool", "plans", "selfcheck", "artifacts", "decisions")}
        rd = Path(cfg["results_dir"])
        self.oracle_cache = Path(cfg["oracle"].get("cache") or rd / "oracle_cache.jsonl")
        self.llm_cache = Path(cfg["llm"].get("cache") or rd / "llm_cache.jsonl")
        (self.dir / "config.yaml").write_text(yaml.safe_dump(_portable(cfg), sort_keys=False, allow_unicode=True))
        self._data = None
        self._models = None
        self._assurer = None
        self._llm = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ run lock
    def acquire_lock(self) -> None:
        """Refuse to run if another live process is working on the same run_id (avoids
        duplicated LLM calls/simulations and interleaved records). Stale locks are taken over."""
        import atexit
        import os
        lock = self.dir / ".lock"
        if lock.exists():
            try:
                pid = int(lock.read_text().strip() or 0)
            except ValueError:
                pid = 0
            alive = False
            if pid > 0:
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
            if alive:
                raise SystemExit(f"run '{self.cfg['run_id']}' is already in progress (pid {pid}). "
                                 f"Wait for it, stop it (kill -- -{pid}), or use another --run-id.")
        lock.write_text(str(os.getpid()))

        def _release():
            try:
                if lock.read_text().strip() == str(os.getpid()):
                    lock.unlink()
            except OSError:
                pass
        atexit.register(_release)

    # ------------------------------------------------------------ lazy resources
    @property
    def data(self):
        if self._data is None:
            df = load_dataset(self.cfg["dataset"])
            if self.cfg["assurer"].get("train_labels", "dataset") == "simulator":
                df = self.relabel(df)
            tr, te = split(df, **self.cfg["split"])
            self._data = (df, tr, te)
        return self._data

    def relabel(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace the requirement labels of every dataset row by the verdicts of the simulator used
        for the evaluation (same thresholds and check, separate seeds). Cached in the oracle cache."""
        from ebe.oracle.mdp_oracle import evaluate, success_table
        a, o = self.cfg["assurer"], self.cfg["oracle"]
        R = int(a.get("label_reps", 1))
        X = df[FEATURES].values.tolist()
        log(f"labels: re-simulating {len(X)} dataset rows x {R} rep(s) with the simulator ...")
        recs = evaluate(X, reps=R, workers=o["workers"], cache_path=self.oracle_cache,
                        n_steps=o["n_steps"], base_seed=int(a.get("label_base_seed", 2027)))
        S = success_table(X, recs, R, o["thresholds"], o["check"])          # (N, R, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            frac = np.nanmean(S, axis=1)
        ok = np.isfinite(frac).all(1)
        new = df.copy()
        new.loc[ok, REQ_COLS] = (frac[ok] >= 0.5).astype(int)
        agree = (new[REQ_COLS].to_numpy() == df[REQ_COLS].to_numpy()).mean(0)
        rep = {"rows": len(df), "relabelled": int(ok.sum()), "label_reps": R,
               "label_base_seed": int(a.get("label_base_seed", 2027)),
               "agreement_with_dataset": dict(zip(RIDS, np.round(agree, 4).tolist())),
               "positive_rate_dataset": dict(zip(RIDS, df[REQ_COLS].mean().round(4).tolist())),
               "positive_rate_simulator": dict(zip(RIDS, new[REQ_COLS].mean().round(4).tolist()))}
        (self.dir / "labels_report.json").write_text(json.dumps(rep, indent=1))
        out = new[REQ_COLS].copy()
        out.insert(0, "row", df.index)
        out.to_csv(self.dir / "labels_simulator.csv", index=False)
        log(f"labels: agreement with dataset labels {rep['agreement_with_dataset']}; "
            f"positive rate {rep['positive_rate_dataset']} -> {rep['positive_rate_simulator']}")
        return new

    def reuse_from(self, src_run_id: str) -> None:
        """Copy situations / plans / self-check of another run so that a new Assurer configuration
        is assessed on exactly the same LLM plans (no LLM calls)."""
        src = Path(self.cfg["results_dir"]) / src_run_id
        if not (src / "plans.jsonl").exists():
            raise SystemExit(f"--reuse-from: {_rel(src)} has no plans.jsonl")
        for n in ("situations", "feasibility_pool", "plans", "selfcheck"):
            f = src / f"{n}.jsonl"
            if f.exists() and not self.p[n].exists():
                shutil.copy(f, self.p[n])
                log(f"reuse: {n}.jsonl <- {_rel(f)}")

    def models(self):
        if self._models is None:
            from ebe.assurer.models import RequirementModels
            path = self.dir / "models.pkl"
            if path.exists():
                self._models = RequirementModels.load(path)
            else:
                a = self.cfg["assurer"]
                _, tr, te = self.data
                log("training requirement models (M3) ...")
                m = RequirementModels(a["candidates"], a["cv_folds"], a["calibrate"],
                                      monotone=a.get("monotone_cf", False)).fit(tr)
                m.evaluate(te)
                m.save(path)
                (self.dir / "models_report.json").write_text(json.dumps(m.report, indent=1))
                self._models = m
        return self._models

    def fallback_cf(self) -> list[float]:
        fb = self.cfg["assurer"]["fallback"]
        if isinstance(fb, (list, tuple)):
            return [float(v) for v in fb]
        path = self.dir / "fallback.json"
        if path.exists():
            return json.loads(path.read_text())["cf"]
        from ebe.assurer.artifact import choose_fallback_auto
        _, tr, _ = self.data
        res = choose_fallback_auto(self.models().predict_proba, tr[OF].values, self.cfg["assurer"]["tau"],
                                   self.cfg["assurer"]["fallback_grid_step"])
        path.write_text(json.dumps(res, indent=1))
        return res["cf"]

    def assurer(self):
        if self._assurer is None:
            from ebe.assurer.artifact import Assurer, make_background
            a = self.cfg["assurer"]
            _, tr, _ = self.data
            bg = make_background(tr[FEATURES].values, a["background_size"], self.cfg["seed"])
            self._assurer = Assurer(self.models(), bg, self.fallback_cf(), a["tau"], a["top_k"],
                                    a["grid_step"], a["refine_step"], a["risk_step"],
                                    repair_margin=a.get("repair_margin", 0.0),
                                    robust_repair=a.get("robust_repair", False),
                                    repair_rule=a.get("repair_rule", "toward_safe"),
                                    rule_variants=a.get("rule_variants") or [],
                                    segment_step=a.get("segment_step", 0.05),
                                    effect_eps=a.get("effect_eps", 0.02),
                                    operational=a.get("operational_constraints") or [])
            if a.get("ensemble_variant"):
                self._assurer.set_ensemble(self.ensemble(), a["grid_step"])
        return self._assurer

    def ensemble(self):
        from ebe.assurer.models import ModelEnsemble
        path = self.dir / "ensemble.pkl"
        if path.exists():
            return ModelEnsemble.load(path)
        _, tr, _ = self.data
        log("training model ensemble for variant C-ENS ...")
        e = ModelEnsemble(self.cfg["assurer"].get("ensemble_members", ["gbm", "hgb", "rf"])).fit(tr, verbose=False)
        e.save(path)
        return e

    def llm(self):
        if self._llm is None:
            from ebe.planner.llm_client import make_llm
            self._llm = make_llm(self.cfg["llm"], self.llm_cache)
        return self._llm

    def oracle_eval(self, X, reps):
        from ebe.oracle.mdp_oracle import evaluate
        o = self.cfg["oracle"]
        return evaluate(X, reps=reps, workers=o["workers"], cache_path=self.oracle_cache,
                        n_steps=o["n_steps"], base_seed=o["base_seed"])

    def success(self, X, recs, reps):
        from ebe.oracle.mdp_oracle import success_table
        o = self.cfg["oracle"]
        return success_table(X, recs, reps, o["thresholds"], o["check"])

    # ------------------------------------------------------------ stages
    def stage_models(self):
        m = self.models()
        t = m.report.get("test", {})
        log("models: " + ", ".join(f"{k}: AUC {v['auc']:.3f}" for k, v in t.items() if "auc" in v))

    def stage_situations(self, force: bool = False):
        if self.p["situations"].exists() and not force:
            log(f"situations: exists ({len(read_jsonl(self.p['situations']))}), skipping")
            return
        sc, o = self.cfg["situations"], self.cfg["oracle"]
        _, _, te = self.data
        cands = candidate_situations(te, sc["require_violation"])
        rng = np.random.default_rng(sc["seed"])
        pool = [cands[i] for i in rng.permutation(len(cands))[:sc["pool_size"]]]
        fb = self.fallback_cf()
        X = [fb + s["of"] for s in pool]
        log(f"situations: screening {len(pool)} candidates with the simulator (safe mode {fb}) ...")
        R = o["feasibility_reps"]
        recs = self.oracle_eval(X, R)
        S = self.success(X, recs, R)                       # (N, R, 4)
        sr = np.nanmean(S.min(axis=2), axis=1)
        from ebe.oracle.analytic import get_analytic
        A = get_analytic()
        for s, v, x in zip(pool, sr, X):
            s["feasibility_sr"] = float(v)
            s["feasible"] = bool(v >= sc["feasible_min_sr"])
            s["safe_mode_true_margins"] = dict(zip(RIDS, np.round(A.margins(x, o["thresholds"]), 4).tolist()))
        write_jsonl(self.p["feasibility_pool"], pool)
        pick = stratified_pick(pool, sc["n"], sc["feasible_fraction"], sc["seed"])
        write_jsonl(self.p["situations"], pick)
        log(f"situations: pool feasible share {np.mean([s['feasible'] for s in pool]):.2f}; picked {len(pick)} "
            f"({sum(s['feasible'] for s in pick)} feasible)")

    def _parallel(self, tasks, fn, out_path, label):
        n = len(tasks)
        if n == 0:
            log(f"{label}: nothing to do")
            return
        conc = max(1, int(self.cfg["llm"].get("concurrency", 8)))
        t0, done = time.time(), 0
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(fn, t) for t in tasks]
            for f in as_completed(futs):
                rec = f.result()
                with self._lock:
                    append_jsonl(out_path, rec)
                done += 1
                if done % 10 == 0 or done == n:
                    log(f"{label}: {done}/{n} ({time.time() - t0:.0f}s)")

    def stage_plan(self):
        from ebe.planner.llm_client import validate_plan
        from ebe.planner.prompts import PLAN_SCHEMA, planner_messages
        sits = read_jsonl(self.p["situations"])
        k = int(self.cfg["llm"]["k"])
        done = {(r["situation_id"], r["sample_id"]) for r in read_jsonl(self.p["plans"]) if r.get("ok")}
        tasks = [(s, j) for s in sits for j in range(k) if (s["situation_id"], j) not in done]
        llm = self.llm()

        def one(t):
            s, j = t
            seed = stable_int([self.cfg["llm"]["seed"], s["situation_id"], j]) % (2 ** 31 - 1)
            r = llm.chat_json(planner_messages(s), PLAN_SCHEMA, "plan", seed=seed, validator=validate_plan)
            rec = {"situation_id": s["situation_id"], "sample_id": j, "seed": seed, "ok": r["ok"],
                   "model": getattr(llm, "model", None), "latency_s": r.get("latency_s"),
                   "attempts": r.get("attempts"), "cached": r.get("cached"), "usage": r.get("usage"),
                   "errors": r.get("errors")}
            if r["ok"]:
                rec["plan"] = r["parsed"]
                rec["cf_plan"] = [r["parsed"][c] for c in CF_KEYS]
            return rec

        log(f"plan: {len(tasks)} LLM calls ({len(sits)} situations x k={k}, {len(done)} done)")
        self._parallel(tasks, one, self.p["plans"], "plan")

    def _ok_plans(self):
        best = {}
        for r in read_jsonl(self.p["plans"]):
            key = (r["situation_id"], r["sample_id"])
            if r.get("ok") or key not in best:
                best[key] = r
        return [r for r in best.values() if r.get("ok")]

    def stage_selfcheck(self):
        from ebe.baselines.selfcheck import run_selfcheck
        sits = {s["situation_id"]: s for s in read_jsonl(self.p["situations"])}
        done = {(r["situation_id"], r["sample_id"]) for r in read_jsonl(self.p["selfcheck"])}
        plans = [p for p in self._ok_plans() if (p["situation_id"], p["sample_id"]) not in done]
        llm, fb = self.llm(), self.fallback_cf()
        mr = int(self.cfg["selfcheck"]["max_revisions"])

        def one(p):
            t0 = time.perf_counter()
            r = run_selfcheck(llm, sits[p["situation_id"]], p["plan"], fb, seed=p["seed"] + 17, max_revisions=mr)
            r.update({"situation_id": p["situation_id"], "sample_id": p["sample_id"],
                      "wall_s": round(time.perf_counter() - t0, 3)})
            return r

        log(f"selfcheck: {len(plans)} plans to check")
        self._parallel(plans, one, self.p["selfcheck"], "selfcheck")

    def stage_assure(self):
        from ebe.assurer.framework import side_effect_check
        sits = {s["situation_id"]: s for s in read_jsonl(self.p["situations"])}
        done = {(r["situation_id"], r["sample_id"]) for r in read_jsonl(self.p["artifacts"])}
        plans = [p for p in self._ok_plans() if (p["situation_id"], p["sample_id"]) not in done]
        A = self.assurer()
        a = self.cfg["assurer"]
        log(f"assure: {len(plans)} plans")
        t0 = time.time()
        for i, p in enumerate(plans, 1):
            s = sits[p["situation_id"]]
            art = A.assess(s["of"], p["cf_plan"], cf_current=s["cf_current"])     # numbers only
            claims = p["plan"].get("expected_effects", [])
            # reporting only: the planner's claims vs the Assurer's view of the same adaptation
            art["rationale_check"] = A.rationale_check(s["of"], s["cf_current"], p["cf_plan"], claims,
                                                       art.get("consequences"))
            art["side_effect_check"] = side_effect_check(art.get("consequences"), claims)
            variants = A.decide_variants(s["of"], p["cf_plan"], art, a["rho"], a["tau_sensitivity"],
                                         a.get("repair_margins", []))
            append_jsonl(self.p["artifacts"], {"situation_id": p["situation_id"], "sample_id": p["sample_id"],
                                               "artifact": art, "variants": variants})
            if i % 20 == 0 or i == len(plans):
                log(f"assure: {i}/{len(plans)} ({time.time() - t0:.0f}s)")

    def stage_decisions(self):
        sits = {s["situation_id"]: s for s in read_jsonl(self.p["situations"])}
        sc = {(r["situation_id"], r["sample_id"]): r for r in read_jsonl(self.p["selfcheck"])}
        ar = {(r["situation_id"], r["sample_id"]): r for r in read_jsonl(self.p["artifacts"])}
        fb = self.fallback_cf()
        rows = []
        for p in self._ok_plans():
            key = (p["situation_id"], p["sample_id"])
            s = sits[p["situation_id"]]
            base = {"situation_id": key[0], "sample_id": key[1]}
            rows.append({**base, "variant": "A", "decision": "EXECUTE", "executed_cf": p["cf_plan"]})
            rows.append({**base, "variant": "S", "decision": "FALLBACK", "executed_cf": fb})
            rows.append({**base, "variant": "N", "decision": "KEEP", "executed_cf": s["cf_current"]})
            if key in sc:
                rows.append({**base, "variant": "B", "decision": sc[key]["decision"],
                             "executed_cf": sc[key]["executed_cf"]})
            if key in ar:
                for v, d in ar[key]["variants"].items():
                    rows.append({**base, "variant": v, "decision": d["decision"], "executed_cf": d["executed_cf"]})
        write_jsonl(self.p["decisions"], rows)
        log(f"decisions: {len(rows)} rows, variants {sorted({r['variant'] for r in rows})}")

    def _decision_X(self):
        sits = {s["situation_id"]: s for s in read_jsonl(self.p["situations"])}
        dec = read_jsonl(self.p["decisions"])
        X = [list(map(float, d["executed_cf"])) + sits[d["situation_id"]]["of"] for d in dec]
        return dec, sits, X

    def stage_oracle(self):
        dec, sits, X = self._decision_X()
        self.oracle_eval(X, self.cfg["oracle"]["reps"])

    def stage_merge(self):
        from ebe.oracle.mdp_oracle import config_key
        dec, sits, X = self._decision_X()
        R = self.cfg["oracle"]["reps"]
        recs = self.oracle_eval(X, R)                      # all cached after stage_oracle
        S = self.success(X, recs, R)                        # (N, R, 4)
        long = []
        for d, x, s in zip(dec, X, S):
            sit = sits[d["situation_id"]]
            row = {"situation_id": d["situation_id"], "sample_id": d["sample_id"], "variant": d["variant"],
                   "decision": d["decision"], **{f"cf_{i}": v for i, v in enumerate(d["executed_cf"])},
                   "qd": quality_distance(d["executed_cf"]), "oracle_key": config_key(x),
                   "n_reps": int(np.isfinite(s[:, 0]).sum()),
                   "sr": float(np.nanmean(s.min(axis=1))),
                   **{f"sr_{rid}": float(np.nanmean(s[:, j])) for j, rid in enumerate(RIDS)},
                   "feasible": sit.get("feasible"), "feasibility_sr": sit.get("feasibility_sr"),
                   "n_violated_current": len(sit["violated"]),
                   "smoke_level": sit["difficulty"]["smoke_level"], "firm": sit["difficulty"]["firm_obstacle"]}
            long.append(row)
        L = pd.DataFrame(long)
        L.to_csv(self.dir / "results_long.csv", index=False)

        # plan-level table (RQ2/RQ3)
        plans = {(p["situation_id"], p["sample_id"]): p for p in self._ok_plans()}
        sc = {(r["situation_id"], r["sample_id"]): r for r in read_jsonl(self.p["selfcheck"])}
        ar = {(r["situation_id"], r["sample_id"]): r for r in read_jsonl(self.p["artifacts"])}
        A = L[L.variant == "A"].set_index(["situation_id", "sample_id"])
        rows = []
        for key, p in plans.items():
            sit = sits[key[0]]
            r = {"situation_id": key[0], "sample_id": key[1], "feasible": sit.get("feasible"),
                 "feasibility_sr": sit.get("feasibility_sr"),
                 **{f"plan_{c}": v for c, v in zip(CF_KEYS, p["cf_plan"])},
                 "qd_plan": quality_distance(p["cf_plan"]), "planner_latency_s": p.get("latency_s"),
                 "planner_attempts": p.get("attempts")}
            if key in A.index:
                a = A.loc[key]
                r.update({"A_sr": a["sr"], **{f"A_sr_{rid}": a[f"sr_{rid}"] for rid in RIDS}})
            if key in sc:
                b = sc[key]
                r.update({"B_decision": b["decision"], "B_rounds": b["rounds"], "B_llm_calls": b["llm_calls"],
                          "B_llm_latency_s": b["llm_latency_s"],
                          "B_first_verdict": (b["history"][0].get("check") or {}).get("verdict")
                          if b["history"] else None})
            if key in ar:
                art, var = ar[key]["artifact"], ar[key]["variants"]
                rc = [c for c in art.get("rationale_check", []) if c.get("valid") and c.get("checkable", True)]
                rc_req = [c for c in rc if (c.get("attribute") or c["claim"].get("requirement")) in RIDS]
                rk_p = art.get("risk_counterfactual_plan") or {}
                cons = art.get("consequences") or {}
                se = art.get("side_effect_check") or {}
                alts = art.get("alternatives") or {}
                r.update({"C_selected": art.get("selected"),
                          **{f"dp_{rid}": v for rid, v in (cons.get("delta_p") or {}).items()},
                          "n_claims_req": len(rc_req), "n_claims_req_consistent": sum(c["consistent"] for c in rc_req),
                          "n_undesirable": se.get("n_undesirable"),
                          "n_undesirable_acknowledged": se.get("n_acknowledged"),
                          "n_undesirable_req": se.get("n_undesirable_requirements"),
                          "n_unacknowledged_req": se.get("n_unacknowledged_requirements"),
                          **{f"alt_{k}_found": v.get("found") for k, v in alts.items()},
                          **{f"alt_{k}_qd": (v.get("quality") or {}).get("quality distance")
                             for k, v in alts.items()}})
                r.update({"C_decision": art["decision"], "min_p": art["min_p"],
                          **{f"p_{rid}": art["expected_satisfaction"][rid]["p"] for rid in RIDS},
                          "risk_margin_plan": rk_p.get("margin"),
                          "firm_flip_fails_plan": rk_p.get("firm_flip_fails"),
                          "repair_l1": (art.get("plan_counterfactual") or {}).get("l1_distance")
                          if art["decision"] == "REPAIR" else None,
                          "n_claims": len(rc), "n_claims_consistent": sum(c["consistent"] for c in rc),
                          "n_claims_change_mismatch": sum(not c["change_matches_plan"] for c in rc),
                          **{f"t_{k}_ms": v for k, v in art["timing_ms"].items()},
                          **{f"dec_{v}": d["decision"] for v, d in var.items()}})
            rows.append(r)
        W = pd.DataFrame(rows)
        W.to_csv(self.dir / "plans_wide.csv", index=False)
        log(f"merge: results_long.csv ({len(L)} rows), plans_wide.csv ({len(W)} rows)")
        try:                                   # ground truth of the predicted consequences (analytic oracle)
            from ebe.analysis.consequences import consequence_table
            CT = consequence_table(plans, sits, ar, self.cfg["oracle"]["thresholds"])
            CT.to_csv(self.dir / "consequences_long.csv", index=False)
            log(f"merge: consequences_long.csv ({len(CT)} rows)")
        except ImportError as e:               # simulator package missing: skip, analysis tolerates it
            log(f"merge: consequences_long.csv skipped ({e})")

    def stage_analyze(self):
        from ebe.analysis.report import analyze_run
        analyze_run(self.dir, self.cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="all", help="comma-separated subset of: " + ",".join(STAGES))
    ap.add_argument("--llm", default=None, help="override llm.backend (openai|mock)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--force-situations", action="store_true")
    ap.add_argument("--reuse-from", default=None, metavar="RUN_ID",
                    help="copy situations/plans/selfcheck of RUN_ID (same results_dir) and re-assess them")
    a = ap.parse_args(argv)
    over = {}
    if a.llm:
        over["llm"] = {"backend": a.llm}
    if a.run_id:
        over["run_id"] = a.run_id
    cfg = load_config(a.config, **over)
    run = Run(cfg)
    run.acquire_lock()
    if a.reuse_from:
        run.reuse_from(a.reuse_from)
    stages = STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    log(f"run {cfg['run_id']} -> {_rel(run.dir)}; stages: {stages}")
    for st in stages:
        if st not in STAGES:
            raise SystemExit(f"unknown stage {st}")
        t0 = time.time()
        if st == "situations":
            run.stage_situations(force=a.force_situations)
        else:
            getattr(run, f"stage_{st}")()
        log(f"stage {st} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
