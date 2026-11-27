"""M1: dataset, train/test split, situation sampling and natural-language rendering.

Split: 60/40 with random_state=42, identical to XDA/XDA-II/GLASS (profiler.py), so
the Assurer's models are trained on exactly the same rows as in prior work and
situations are drawn from the held-out 40%.

A *situation* = (OF, current CF) of a test row whose current configuration
violates at least one requirement according to the dataset label (what the
Monitor/Analyze step observes). Feasibility of a situation is judged with the
simulator on the safe-mode configuration (see runner.stage_situations).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ebe.config import CF, CF_KEYS, FEATURES, OF, OF_KEYS, REQ_COLS, REQUIREMENTS, COL2RID


def load_dataset(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + REQ_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"dataset lacks columns {missing}")
    df = df[FEATURES + REQ_COLS].copy()
    for c in REQ_COLS:
        df[c] = df[c].astype(bool).astype(int)
    df["firm obstacle"] = (df["firm obstacle"] >= 0.5).astype(int)
    df.index.name = "row"
    return df


def split(df: pd.DataFrame, test_size: float = 0.4, random_state: int = 42):
    train, test = train_test_split(df, test_size=test_size, random_state=random_state)
    return train, test


# ------------------------------------------------------------------ situations
def make_situation(row_index: int, row: pd.Series, sid: str) -> dict:
    of = [float(row[f]) for f in OF]
    cf = [float(row[f]) for f in CF]
    labels = {COL2RID[c]: int(row[c]) for c in REQ_COLS}
    violated = sorted([r for r, v in labels.items() if v == 0])
    return {
        "situation_id": sid,
        "row_index": int(row_index),
        "of": of,
        "cf_current": cf,
        "labels_current": labels,
        "violated": violated,
        "difficulty": {
            "n_violated": len(violated),
            "smoke_level": smoke_level(of[1]),
            "firm_obstacle": int(of[4]),
            "obstacle_distance_level": distance_level(of[3]),
        },
    }


def candidate_situations(test: pd.DataFrame, require_violation: bool = True) -> list[dict]:
    rows = []
    for i, (idx, r) in enumerate(test.iterrows()):
        if require_violation and int(r[REQ_COLS].min()) == 1:
            continue
        rows.append(make_situation(idx, r, sid=f"t{idx:04d}"))
    return rows


def stratified_pick(cands: list[dict], n: int, feasible_fraction: float, seed: int) -> list[dict]:
    """Pick n situations with the requested share of feasible ones (falls back to what exists)."""
    rng = np.random.default_rng(seed)
    feas = [c for c in cands if c.get("feasible")]
    infeas = [c for c in cands if not c.get("feasible")]
    n_f = min(len(feas), int(round(n * feasible_fraction)))
    n_i = min(len(infeas), n - n_f)
    if n_f + n_i < n:                                   # top up from whichever has rows left
        n_f = min(len(feas), n - n_i)
    pick = [feas[i] for i in rng.permutation(len(feas))[:n_f]] + \
           [infeas[i] for i in rng.permutation(len(infeas))[:n_i]]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    for j, s in enumerate(pick):
        s["situation_id"] = f"s{j:03d}_{s['situation_id']}"
    return pick


# ------------------------------------------------------------------ NL rendering
def smoke_level(v: float) -> str:
    return "none" if v < 33.4 else ("thin" if v < 66.7 else "thick")


def camera_level(v: float) -> str:
    return "low" if v < 33.4 else ("mid" if v < 66.7 else "high")


def distance_level(v: float) -> str:
    return "very close" if v < 15 else ("close" if v < 35 else ("medium" if v < 65 else "far"))


def anchors(name: str, v: float) -> str:
    """Semantic anchor for a 0-100 value (physical ranges from XDA-II Table 1)."""
    if name == "cruise speed":
        return f"~{v / 20:.1f} m/s"
    if name == "image resolution":
        return f"camera quality {camera_level(v)}"
    if name == "illuminance":
        return f"~{40 + v / 100 * (120000 - 40):,.0f} lux"
    if name == "controls responsiveness":
        return f"~{10 + 0.4 * v:.0f} Mbit/s control link"
    if name == "power":
        return f"battery {v:.0f}%"
    if name == "smoke intensity":
        return f"{smoke_level(v)} smoke"
    if name == "obstacle size":
        return f"~{v / 50:.2f} m^3"
    if name == "obstacle distance":
        return f"~{v / 10:.1f} m, {distance_level(v)}"
    if name == "firm obstacle":
        return "yes" if v >= 0.5 else "no"
    raise KeyError(name)


def render_environment(of: Sequence[float]) -> str:
    lines = []
    for name, v in zip(OF, of):
        if name == "firm obstacle":
            lines.append(f"- {name}: {'yes' if v >= 0.5 else 'no'}")
        else:
            lines.append(f"- {name}: {v:.0f}/100 ({anchors(name, v)})")
    return "\n".join(lines)


def render_configuration(cf: Sequence[float]) -> str:
    return "\n".join(f"- {name}: {v:.0f}/100 ({anchors(name, v)})" for name, v in zip(CF, cf))


def cf_dict(cf: Sequence[float]) -> dict:
    return {k: float(v) for k, v in zip(CF_KEYS, cf)}


def of_dict(of: Sequence[float]) -> dict:
    return {k: float(v) for k, v in zip(OF_KEYS, of)}


def quality_distance(cf: Sequence[float]) -> float:
    """Normalised Euclidean distance of a CF to the ideal point I=[100,0,0,0] (GLASS Metric 3), in [0,1]."""
    from ebe.config import IDEAL_CF
    d = (np.asarray(cf, float) - np.asarray(IDEAL_CF)) / 100.0
    return float(np.sqrt((d ** 2).sum() / len(d)))


def requirement_lines() -> str:
    order = sorted(REQUIREMENTS, key=lambda r: r["rid"])
    return "\n".join(f"- {r['rid']}: {r['text']}" for r in order)
