"""M2a: batched, cached, multi-process evaluation with the MDP simulator.

Python API
    recs = evaluate(X, reps=2, workers=8, cache_path="results/oracle_cache.jsonl")
    S = sat_array(recs_for(X), version="v1", check="hdi")      # (N, reps, 4) bool

CLI (run inside tmux on the GPU box; it only needs CPU)
    python -m ebe.oracle.mdp_oracle --in configs.jsonl --out sims.jsonl --reps 2 --workers 14

Input rows: JSON objects with "x" (9 numbers in FEATURES order) or the 9 feature
names as keys; CSV with the feature columns also works. Every (config, rep) is
simulated once with a deterministic seed; results are appended to the cache as
they finish, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ebe.config import FEATURES, REQ_COLS, default_workers
from ebe.utils import append_jsonl, read_jsonl, stable_int

ROUND = 2  # decimals used for the cache key


def config_key(x: Sequence[float]) -> str:
    vals = []
    for name, v in zip(FEATURES, x):
        v = float(v)
        if name == "firm obstacle":
            v = 1.0 if v >= 0.5 else 0.0
        if name == "power":
            v = float(int(min(max(v, 0.0), 100.0)))   # simulator casts power to int
        v = min(max(v, 0.0), 100.0)
        vals.append(f"{round(v, ROUND):g}")
    return "|".join(vals)


def key_to_x(key: str) -> list[float]:
    return [float(v) for v in key.split("|")]


def rep_seed(key: str, rep: int, base_seed: int) -> int:
    return stable_int([key, int(rep), int(base_seed)]) % (2 ** 31 - 1)


def _worker(args):
    key, rep, seed, n_steps, base_seed = args
    from ebe.oracle.simulator import simulate
    try:
        rec = simulate(key_to_x(key), seed=seed, n_steps=n_steps)
        rec.update({"key": key, "rep": rep, "base_seed": base_seed, "ok": True})
    except Exception as e:  # keep going; failures are recorded
        rec = {"key": key, "rep": rep, "seed": seed, "n_steps": n_steps, "base_seed": base_seed,
               "ok": False, "error": repr(e)}
    return rec


class OracleCache:
    def __init__(self, path: str | os.PathLike | None):
        self.path = Path(path) if path else None
        self.recs: dict[tuple, dict] = {}
        if self.path is not None:
            for r in read_jsonl(self.path):
                if r.get("ok"):
                    self.recs[(r["key"], r["rep"], r["n_steps"], r.get("base_seed"))] = r

    def get(self, key, rep, n_steps, base_seed):
        return self.recs.get((key, rep, n_steps, base_seed))

    def put(self, rec: dict):
        if rec.get("ok"):
            self.recs[(rec["key"], rec["rep"], rec["n_steps"], rec.get("base_seed"))] = rec
        if self.path is not None:
            append_jsonl(self.path, rec)


def evaluate(X: Iterable[Sequence[float]], reps: int = 1, workers: int = 4,
             cache_path: str | os.PathLike | None = None, n_steps: int = 10000,
             base_seed: int = 2026, progress: bool = True) -> list[dict]:
    """Simulate every unique configuration in X `reps` times. Returns one record per
    (unique config, rep), in a deterministic order."""
    keys = list(dict.fromkeys(config_key(x) for x in X))
    cache = OracleCache(cache_path)
    todo = [(k, r, rep_seed(k, r, base_seed), n_steps, base_seed)
            for k in keys for r in range(reps) if cache.get(k, r, n_steps, base_seed) is None]
    if todo:
        t0 = time.time()
        if progress:
            print(f"[oracle] {len(keys)} configs x {reps} reps; {len(todo)} simulations to run "
                  f"on {workers} workers", file=sys.stderr, flush=True)
        # fork on Linux (no re-import of __main__, works from plain scripts and notebooks);
        # spawn elsewhere (macOS: fork is unsafe with system frameworks)
        method = "fork" if sys.platform.startswith("linux") else "spawn"
        pool_ok = workers > 1
        if pool_ok:
            try:  # some sandboxes forbid the POSIX semaphores a process pool needs
                mp.get_context(method).Lock()
                os.sysconf("SC_SEM_NSEMS_MAX")
            except (OSError, PermissionError, ValueError) as e:
                print(f"[oracle] process pool unavailable ({e!r}); running sequentially",
                      file=sys.stderr, flush=True)
                pool_ok = False
        if not pool_ok:
            for i, t in enumerate(todo, 1):
                cache.put(_worker(t))
                if progress and (i % 20 == 0 or i == len(todo)):
                    print(f"[oracle] {i}/{len(todo)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        else:
            if method == "fork":
                from ebe.oracle.simulator import _patch
                _patch()                 # imports mdp_simulator/arviz once; children share the pages
            ctx = mp.get_context(method)
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_worker, t) for t in todo]
                for i, f in enumerate(as_completed(futs), 1):
                    cache.put(f.result())
                    if progress and (i % 20 == 0 or i == len(todo)):
                        el = time.time() - t0
                        eta = el / i * (len(todo) - i)
                        print(f"[oracle] {i}/{len(todo)}  {el:.0f}s elapsed, ~{eta:.0f}s left",
                              file=sys.stderr, flush=True)
    out = []
    for k in keys:
        for r in range(reps):
            rec = cache.get(k, r, n_steps, base_seed)
            if rec is None:
                rec = {"key": k, "rep": r, "n_steps": n_steps, "ok": False, "error": "missing"}
            out.append(rec)
    return out


def sat_of(rec: dict, version: str = "v1", check: str = "hdi") -> list[bool] | None:
    if not rec.get("ok"):
        return None
    return rec["sat"][check][version]


def success_table(X: Sequence[Sequence[float]], recs: list[dict], reps: int,
                  version: str = "v1", check: str = "hdi") -> np.ndarray:
    """(N, reps, 4) float array (nan for failed simulations), aligned with X."""
    idx = {(r["key"], r["rep"]): r for r in recs}
    out = np.full((len(X), reps, len(REQ_COLS)), np.nan)
    for i, x in enumerate(X):
        k = config_key(x)
        for r in range(reps):
            rec = idx.get((k, r))
            s = sat_of(rec, version, check) if rec else None
            if s is not None:
                out[i, r] = np.asarray(s, dtype=float)
    return out


# ---------------------------------------------------------------- CLI
def _read_inputs(path: str) -> list[list[float]]:
    if path.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(path)
        return df[FEATURES].values.tolist()
    rows = []
    for r in read_jsonl(path):
        rows.append(r["x"] if "x" in r else [r[f] for f in FEATURES])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True, help="JSONL cache/output (appended, resumable)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--n-steps", type=int, default=10000)
    ap.add_argument("--base-seed", type=int, default=2026)
    a = ap.parse_args(argv)
    X = _read_inputs(a.inp)
    recs = evaluate(X, a.reps, a.workers, a.out, a.n_steps, a.base_seed)
    ok = sum(r.get("ok", False) for r in recs)
    print(f"done: {ok}/{len(recs)} simulations ok -> {a.out}")


if __name__ == "__main__":
    main()
