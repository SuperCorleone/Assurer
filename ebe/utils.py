"""Small helpers: JSONL I/O, stable hashing, timing."""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def dumps(obj: Any) -> str:
    return json.dumps(obj, cls=_NpEncoder, ensure_ascii=False)


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    # a run killed mid-write can leave a truncated last line
                    continue
    return out


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(dumps(r) + "\n")
    os.replace(tmp, p)


def append_jsonl(path: str | os.PathLike, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(dumps(row) + "\n")
        fh.flush()


def stable_hash(obj: Any, n: int = 16) -> str:
    return hashlib.sha256(dumps(obj).encode()).hexdigest()[:n]


def stable_int(obj: Any) -> int:
    return int(hashlib.sha256(dumps(obj).encode()).hexdigest()[:8], 16)


@contextmanager
def timer(store: dict, key: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = round((time.perf_counter() - t0) * 1000.0, 3)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
