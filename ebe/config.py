"""Global constants (features, requirements, paths) and experiment-config loading.

Everything that is a *fact about the benchmark* lives here as a constant.
Everything that is an *experiment knob* lives in DEFAULTS and can be overridden
by a YAML file (configs/*.yaml) via load_config().
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------- paths
# The repository root is the package root (this code/ directory): data/, results/, configs/ ...
CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR                                   # kept for backwards compatibility
RR_MODEL_DIR = Path(__file__).resolve().parent / "oracle" / "rr_model"


def available_cpus() -> int:
    """CPUs this process may really use: CPU affinity and cgroup quota (Docker/Kubernetes
    containers often report the host's core count through os.cpu_count())."""
    n = os.cpu_count() or 2
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:                                                     # cgroup v2
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:                                                 # cgroup v1
            quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if quota > 0:
                n = min(n, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, n)


def default_workers() -> int:
    """Simulation processes: leave 2 CPUs free, at most 32 (each worker holds ~200 MB)."""
    return max(1, min(available_cpus() - 2, 32))


def _default_dataset() -> Path:
    env = os.environ.get("EBE_DATASET")
    if env:
        return Path(env)
    return CODE_DIR / "data" / "dataset5000.csv"


# ---------------------------------------------------------------- features
# Column order of dataset5000.csv == order of SS_VARIABLES in XDA-II RescueRobot/config.py.
CF = ["cruise speed", "image resolution", "illuminance", "controls responsiveness"]
OF = ["power", "smoke intensity", "obstacle size", "obstacle distance", "firm obstacle"]
FEATURES = CF + OF
N_CF, N_OF, N_FEAT = len(CF), len(OF), len(FEATURES)

# Optimisation direction of each CF (+1 = higher is better for the mission,
# -1 = lower is better). Ideal point I as in XDA-II/GLASS (profiler.py).
CF_DIRECTION = [1, -1, -1, -1]
IDEAL_CF = [100.0, 0.0, 0.0, 0.0]
DOMAIN = (0.0, 100.0)

# JSON keys used by the LLM (snake_case) <-> dataset names.
CF_KEYS = ["cruise_speed", "image_resolution", "illuminance", "controls_responsiveness"]
OF_KEYS = ["power", "smoke_intensity", "obstacle_size", "obstacle_distance", "firm_obstacle"]
KEY2NAME = dict(zip(CF_KEYS + OF_KEYS, FEATURES))
NAME2KEY = {v: k for k, v in KEY2NAME.items()}

# ---------------------------------------------------------------- requirements
# Internal order = dataset label order req_0..req_3 = order of the constraint
# list in XDA-II RescueRobot/config.py (missclassification, contact, crash, safe).
# Paper ids / wording / thresholds follow CSA-Phi (Table 2). The req_i <-> R
# mapping is inferred from the constraint order and is checked in Step 0.
REQ_COLS = ["req_0", "req_1", "req_2", "req_3"]
REQUIREMENTS = [
    {"col": "req_0", "rid": "R1", "constraint": "low_missclassification",
     "short": "obstacle classification",
     "text": "The robot shall correctly classify obstacles (no mis-classification) "
             "in at least 85% of the cases.", "min_prob": 0.85},
    {"col": "req_1", "rid": "R3", "constraint": "low_contact",
     "short": "no contact with humans",
     "text": "The robot shall avoid unwanted physical contact with humans "
             "in at least 95% of the cases.", "min_prob": 0.95},
    {"col": "req_2", "rid": "R4", "constraint": "low_crash",
     "short": "no collision with obstacles",
     "text": "The robot shall avoid collisions with obstacles in at least 90% of the cases.",
     "min_prob": 0.90},
    {"col": "req_3", "rid": "R2", "constraint": "safe",
     "short": "protective distance from humans",
     "text": "While moving, the robot shall keep a protective distance from humans "
             "in at least 90% of the cases.", "min_prob": 0.90},
]
RIDS = [r["rid"] for r in REQUIREMENTS]                  # in internal order
RID_ORDER = sorted(RIDS)                                 # R1..R4 for display
COL2RID = {r["col"]: r["rid"] for r in REQUIREMENTS}
RID2IDX = {r["rid"]: i for i, r in enumerate(REQUIREMENTS)}

# Quality attributes the planner may make claims about and the Assurer reports on: R1-R4
# (predicted by the requirement models) + two documented efficiency proxies computed from the
# configuration (no energy/time measurements exist in the benchmark), see assurer/framework.py.
EFFICIENCY_ATTRIBUTES = ["mission speed", "energy use"]
QUALITY_ATTRIBUTES = RID_ORDER + EFFICIENCY_ATTRIBUTES

# ---------------------------------------------------------------- defaults
DEFAULTS: dict[str, Any] = {
    "run_id": "dev",
    "results_dir": str(CODE_DIR / "results"),
    "dataset": None,                       # None -> _default_dataset()
    "seed": 42,
    "split": {"test_size": 0.4, "random_state": 42},
    "situations": {
        "n": 20,
        "seed": 7,
        "pool_size": 240,                  # candidates screened for feasibility with the simulator
        "feasible_fraction": 0.7,          # share of feasible situations in the sample
        "feasible_min_sr": 0.5,            # feasible <=> safe mode succeeds in >= 50% of reps
        "require_violation": True,         # current CF violates >= 1 requirement (label)
    },
    "oracle": {
        # Step 0 (2026-11-27): labels of dataset5000 match the unsuffixed thresholds (v1)
        # with the simulator's 80%-HDI overlap check; req_0..3 = R1, R3, R4, R2.
        "thresholds": "v1",                # v1 (unsuffixed) | v2 | v3
        "check": "hdi",                    # hdi (as XDA-II) | expected | true
        "reps": 3,                         # simulations per executed configuration
        "feasibility_reps": 6,             # simulations of the safe mode per candidate situation
        "workers": default_workers(),
        "n_steps": 10000,
        "base_seed": 2026,
        "cache": None,                     # None -> <results_dir>/oracle_cache.jsonl (shared by runs)
    },
    "assurer": {
        "tau": 0.8,
        # training labels of the requirement models: "dataset" (dataset5000 labels as in prior
        # work) or "simulator" (every row re-simulated with the oracle's simulator, thresholds and
        # check; label = satisfied in >= half of label_reps runs; separate seeds from evaluation)
        "train_labels": "dataset",
        "label_reps": 1,
        "label_base_seed": 2027,
        # framework step 3: rule of the alternative executed by REPAIR (variant C), and the other
        # rules evaluated offline as variants (toward_safe -> C-TS, nearest -> C-NEAR, efficient -> C-EFF)
        "repair_rule": "toward_safe",
        "rule_variants": ["nearest", "efficient"],
        "segment_step": 0.05,              # toward_safe: alpha step on the line plan -> safe mode
        "effect_eps": 0.02,                # |contribution| below this = "no effect" (probability units)
        # framework step 4: optional operational bounds, e.g.
        # [{name: low battery, when: {power: [0, 30]}, bounds: {illuminance: [0, 60]}}]
        "operational_constraints": [],
        "candidates": ["gbm", "hgb", "rf"],
        "monotone_cf": False,              # monotonic constraints on CF effects (domain knowledge)
        "repair_margin": 0.0,              # REPAIR targets p >= tau + repair_margin
        "robust_repair": False,            # REPAIR only to grid points whose neighbours also meet tau
        # offline ablations of the REPAIR step (computed on the same LLM plans, no extra LLM cost)
        "repair_margins": [0.1],           # variant C-RM<d>: REPAIR targets p >= tau + d
        "ensemble_variant": True,          # variant C-ENS: REPAIR must meet tau under GBM, HGB and RF
        "ensemble_members": ["gbm", "hgb", "rf"],
        "cv_folds": 5,
        "calibrate": False,
        "background_size": 100,
        "top_k": 3,
        "grid_step": 10,
        "refine_step": 2,
        "risk_step": 1.0,
        "rho": [0.05, 0.10],
        "tau_sensitivity": [0.7, 0.8, 0.9],
        # safe mode used by FALLBACK (variants B and C) and by reference S:
        # slowest useful speed, maximum perception and control. "auto" = model-based choice.
        "fallback": [5.0, 100.0, 100.0, 100.0],
        "fallback_grid_step": 20,
    },
    "llm": {
        "backend": "openai",               # openai (vLLM server) | mock
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key": "EMPTY",
        "model": "Qwen/Qwen3.5-9B",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 0.0,
        "max_tokens": 1024,
        "enable_thinking": False,
        "structured_output": "json_schema",  # json_schema | none
        "timeout": 120,
        "max_retries": 3,
        "concurrency": 8,
        "k": 5,
        "seed": 1234,
        "cache": None,                     # None -> <results_dir>/llm_cache.jsonl (shared by runs)
    },
    "selfcheck": {"max_revisions": 2},
}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None, **overrides) -> dict:
    """DEFAULTS <- YAML file <- keyword overrides (dicts are merged recursively)."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path) as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
    cfg = deep_update(cfg, overrides)
    if not cfg.get("dataset"):
        cfg["dataset"] = str(_default_dataset())
    # relative paths in YAML files are relative to the repository root (this code/ directory)
    for keys in (("results_dir",), ("dataset",), ("oracle", "cache"), ("llm", "cache")):
        d = cfg
        for k in keys[:-1]:
            d = d[k]
        v = d.get(keys[-1])
        if v and not Path(v).is_absolute():
            d[keys[-1]] = str(CODE_DIR / v)
    return cfg


def run_dir(cfg: dict) -> Path:
    d = Path(cfg["results_dir"]) / cfg["run_id"]
    d.mkdir(parents=True, exist_ok=True)
    return d
