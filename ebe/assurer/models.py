"""M3: one probabilistic classifier per requirement (the Assurer's knowledge).

Mirrors XDA-II/GLASS model/ModelConstructor.py (pick the best candidate by AUC),
restricted to fast tree ensembles. Selection uses 5-fold CV AUC on the training
split only; the test split is used for reporting (AUC, Brier, ECE, reliability).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ebe.config import FEATURES, REQ_COLS, RIDS


# Domain knowledge (same as the optimisation directions of XDA-II/GLASS): a higher cruise
# speed never helps a requirement; higher image resolution, illuminance and controls
# responsiveness never hurt. OF effects are left unconstrained (e.g. obstacle distance is
# non-monotone). Verified against the simulator's robot.py: every CF modifier is monotone.
MONOTONE_CST = [-1, 1, 1, 1, 0, 0, 0, 0, 0]
SUPPORTS_MONOTONE = {"hgb", "rf"}


def candidate(name: str, seed: int = 1234, monotone: bool = False):
    if monotone and name not in SUPPORTS_MONOTONE:
        raise ValueError(f"{name} does not support monotonic constraints")
    cst = MONOTONE_CST if monotone else None
    if name == "gbm":
        return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed,
                                              monotonic_cst=cst)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=seed,
                                      monotonic_cst=cst)
    if name == "xgb":
        from xgboost import XGBClassifier  # optional dependency
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
                             eval_metric="logloss", random_state=seed, n_jobs=1)
    raise KeyError(name)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append({"bin": [float(bins[b]), float(bins[b + 1])], "n": int(m.sum()),
                    "p_mean": float(p[m].mean()) if m.any() else None,
                    "y_rate": float(y[m].mean()) if m.any() else None})
    return out


class RequirementModels:
    """predict_proba(X) -> (N, 4) probabilities that req_0..req_3 are satisfied."""

    def __init__(self, candidates: Sequence[str] = ("gbm", "hgb", "rf"), cv_folds: int = 5,
                 calibrate: bool = False, seed: int = 1234, monotone: bool = False):
        self.monotone = monotone
        self.candidates = [c for c in candidates if not monotone or c in SUPPORTS_MONOTONE]
        if not self.candidates:
            raise ValueError("no candidate model supports monotonic constraints")
        self.cv_folds = cv_folds
        self.calibrate = calibrate
        self.seed = seed
        self.models: list = []
        self.report: dict = {}

    def fit(self, train: pd.DataFrame, verbose: bool = True) -> "RequirementModels":
        X = train[FEATURES].values.astype(float)
        self.models, rep = [], {"selection": {}, "fit_seconds": {}}
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        for col, rid in zip(REQ_COLS, RIDS):
            y = train[col].values.astype(int)
            scores = {}
            for name in self.candidates:
                try:
                    est = candidate(name, self.seed, self.monotone)
                except ImportError:
                    continue
                scores[name] = float(cross_val_score(est, X, y, cv=skf, scoring="roc_auc").mean())
            best = max(scores, key=scores.get)
            t0 = time.perf_counter()
            est = candidate(best, self.seed, self.monotone)
            if self.calibrate:
                est = CalibratedClassifierCV(est, method="isotonic", cv=self.cv_folds)
            est.fit(X, y)
            rep["fit_seconds"][col] = round(time.perf_counter() - t0, 3)
            rep["selection"][col] = {"rid": rid, "cv_auc": scores, "chosen": best}
            if verbose:
                print(f"[models] {col} ({rid}): " + ", ".join(f"{k}={v:.3f}" for k, v in scores.items())
                      + f" -> {best}")
            self.models.append(est)
        self.report = rep
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])

    def evaluate(self, test: pd.DataFrame) -> dict:
        X = test[FEATURES].values.astype(float)
        P = self.predict_proba(X)
        out = {}
        for j, (col, rid) in enumerate(zip(REQ_COLS, RIDS)):
            y = test[col].values.astype(int)
            out[col] = {"rid": rid, "auc": float(roc_auc_score(y, P[:, j])),
                        "brier": float(brier_score_loss(y, P[:, j])), "ece": ece(y, P[:, j]),
                        "pos_rate": float(y.mean()), "reliability": reliability(y, P[:, j])}
        yall = test[REQ_COLS].min(axis=1).values.astype(int)
        pall = P.prod(axis=1)
        out["all4_product"] = {"auc": float(roc_auc_score(yall, pall)),
                               "brier": float(brier_score_loss(yall, pall)), "pos_rate": float(yall.mean())}
        self.report["test"] = out
        return out

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "RequirementModels":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class ModelEnsemble:
    """Several model families per requirement (no selection). Used to make REPAIR
    counterfactuals robust to model multiplicity: a repaired configuration must be expected
    to satisfy the requirements under *every* member (agg="min", pessimistic), so the search
    cannot exploit the extrapolation artefacts of a single model."""

    def __init__(self, names: Sequence[str] = ("gbm", "hgb", "rf"), seed: int = 1234,
                 monotone: bool = False, agg: str = "min"):
        self.names = [n for n in names if not monotone or n in SUPPORTS_MONOTONE]
        self.seed, self.monotone, self.agg = seed, monotone, agg
        self.members: dict[str, list] = {}

    def fit(self, train: pd.DataFrame, verbose: bool = True) -> "ModelEnsemble":
        X = train[FEATURES].values.astype(float)
        for n in self.names:
            self.members[n] = [candidate(n, self.seed, self.monotone).fit(X, train[c].values.astype(int))
                               for c in REQ_COLS]
            if verbose:
                print(f"[ensemble] fitted {n}")
        return self

    def predict_members(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.stack([np.column_stack([m.predict_proba(X)[:, 1] for m in ms]) for ms in self.members.values()])

    def predict_proba(self, X) -> np.ndarray:
        P = self.predict_members(X)
        return P.min(0) if self.agg == "min" else P.mean(0)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "ModelEnsemble":
        with open(path, "rb") as fh:
            return pickle.load(fh)
