"""M7: LLM client for an OpenAI-compatible server (vLLM), with JSON-schema structured
output, retries, timing and a persistent cache (re-runs never pay for the same call).

MockLLM implements the same interface without a GPU, for wiring tests on a laptop.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np

from ebe.config import CF_KEYS
from ebe.utils import append_jsonl, read_jsonl, stable_hash, stable_int

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str) -> dict:
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError(f"no JSON object in: {text[:200]!r}")
        t = t[i:j + 1]
    return json.loads(t)


def validate_plan(d: dict) -> dict:
    out = {"rationale": str(d.get("rationale", "")), "expected_effects": [], "clamped": []}
    for k in CF_KEYS:
        v = float(d[k])
        if not np.isfinite(v):
            raise ValueError(f"{k} not finite")
        if v < 0 or v > 100:
            out["clamped"].append(k)
        out[k] = float(min(max(v, 0.0), 100.0))
    for e in d.get("expected_effects") or []:
        if not isinstance(e, dict):
            continue
        att = e.get("attribute", e.get("requirement"))     # "requirement": schema of the pilot run
        if att is not None and {"feature", "change", "effect"} <= set(e):
            out["expected_effects"].append({"feature": e["feature"], "change": e["change"],
                                            "attribute": att, "effect": e["effect"]})
    return out


def validate_selfcheck(d: dict) -> dict:
    verdict = str(d["verdict"]).strip().lower()
    if verdict not in ("approve", "reject"):
        raise ValueError(f"bad verdict {verdict!r}")
    viol = [v for v in (d.get("violated") or []) if v in ("R1", "R2", "R3", "R4")]
    return {"critique": str(d.get("critique", "")), "violated": viol, "verdict": verdict}


class _Cache:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.d = {}
        if self.path:
            for r in read_jsonl(self.path):
                if r.get("ok"):
                    self.d[r["key"]] = r

    def get(self, key):
        return self.d.get(key)

    def put(self, rec):
        with self.lock:
            self.d[rec["key"]] = rec
            if self.path:
                append_jsonl(self.path, rec)


class LLMClient:
    def __init__(self, cfg: dict, cache_path=None):
        from openai import OpenAI
        self.cfg = dict(cfg)
        import openai
        from urllib.parse import urlparse
        local = urlparse(cfg["base_url"]).hostname in ("localhost", "127.0.0.1", "::1")
        # a local vLLM server must not be reached through HTTP(S)_PROXY settings of the shell
        http_client = openai.DefaultHttpxClient(trust_env=False) if local else None
        self.client = OpenAI(base_url=cfg["base_url"], api_key=cfg.get("api_key", "EMPTY"),
                             timeout=cfg.get("timeout", 120), max_retries=1, http_client=http_client)
        self.cache = _Cache(cache_path)
        self.model = cfg["model"]

    def _params(self, seed: int) -> dict:
        c = self.cfg
        return {"model": self.model, "temperature": c["temperature"], "top_p": c["top_p"],
                "top_k": c.get("top_k"), "presence_penalty": c.get("presence_penalty", 0.0),
                "max_tokens": c["max_tokens"], "seed": int(seed),
                "enable_thinking": c.get("enable_thinking", False),
                "structured_output": c.get("structured_output", "json_schema")}

    def chat_json(self, messages: list[dict], schema: dict, schema_name: str, seed: int, validator=None) -> dict:
        params = self._params(seed)
        key = stable_hash({"messages": messages, "schema_name": schema_name, "schema": schema, **params}, 24)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        errors, t_all = [], time.perf_counter()
        for attempt in range(int(self.cfg.get("max_retries", 3))):
            kwargs = {"model": self.model, "messages": messages, "temperature": params["temperature"],
                      "top_p": params["top_p"], "max_tokens": params["max_tokens"],
                      "presence_penalty": params["presence_penalty"],
                      "seed": params["seed"] + 7919 * attempt}
            extra = {"chat_template_kwargs": {"enable_thinking": params["enable_thinking"]}}
            if params["top_k"] is not None:
                extra["top_k"] = params["top_k"]
            if params["structured_output"] == "json_schema":
                kwargs["response_format"] = {"type": "json_schema",
                                             "json_schema": {"name": schema_name, "schema": schema, "strict": True}}
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs, extra_body=extra)
                msg = resp.choices[0].message
                content = msg.content
                parsed = parse_json(content)
                if validator:
                    parsed = validator(parsed)
                usage = getattr(resp, "usage", None)
                rec = {"key": key, "ok": True, "schema": schema_name, "parsed": parsed, "raw": content,
                       "reasoning": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None),
                       "latency_s": round(time.perf_counter() - t0, 3),
                       "latency_total_s": round(time.perf_counter() - t_all, 3),
                       "attempts": attempt + 1, "errors": errors,
                       "usage": {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                                 "completion_tokens": getattr(usage, "completion_tokens", None)},
                       "finish_reason": resp.choices[0].finish_reason, "params": params}
                self.cache.put(rec)
                return {**rec, "cached": False}
            except Exception as e:  # network, schema, parse or validation error -> retry
                errors.append(f"{type(e).__name__}: {str(e)[:300]}")
        return {"key": key, "ok": False, "schema": schema_name, "errors": errors, "params": params,
                "latency_total_s": round(time.perf_counter() - t_all, 3), "cached": False}

    def ping(self) -> dict:
        t0 = time.perf_counter()
        models = [m.id for m in self.client.models.list().data]
        return {"models": models, "latency_s": round(time.perf_counter() - t0, 3)}


class MockLLM:
    """Deterministic stand-in for wiring tests (no GPU). Plans are random but plausible;
    the self-check approves ~60% of plans. Never use its numbers in the paper."""

    model = "mock"

    def __init__(self, cfg: dict | None = None, cache_path=None):
        self.cfg = cfg or {}

    def chat_json(self, messages, schema, schema_name, seed, validator=None) -> dict:
        rng = np.random.default_rng(stable_int([stable_hash(messages), int(seed)]))
        t0 = time.perf_counter()
        if schema_name == "plan":
            if rng.random() < 0.5:   # conservative plan
                vals = {"cruise_speed": rng.uniform(5, 60), "image_resolution": rng.uniform(50, 100),
                        "illuminance": rng.uniform(50, 100), "controls_responsiveness": rng.uniform(50, 100)}
            else:                    # aggressive plan
                vals = {"cruise_speed": rng.uniform(60, 98), "image_resolution": rng.uniform(2, 50),
                        "illuminance": rng.uniform(2, 50), "controls_responsiveness": rng.uniform(2, 50)}
            parsed = {"rationale": "Mock rationale: slow down and improve perception in this environment.",
                      **{k: round(float(v)) for k, v in vals.items()},
                      "expected_effects": [{"feature": "cruise_speed", "change": "decrease",
                                            "attribute": "R2", "effect": "improve"},
                                           {"feature": "image_resolution", "change": "increase",
                                            "attribute": "R1", "effect": "improve"},
                                           {"feature": "cruise_speed", "change": "decrease",
                                            "attribute": "mission speed", "effect": "worsen"}]}
        else:
            ok = rng.random() < 0.6
            parsed = {"critique": "Mock critique: reduce cruise speed." if not ok else "Looks fine.",
                      "violated": [] if ok else ["R2"], "verdict": "approve" if ok else "reject"}
        if validator:
            parsed = validator(parsed)
        return {"key": None, "ok": True, "schema": schema_name, "parsed": parsed, "raw": json.dumps(parsed),
                "latency_s": round(time.perf_counter() - t0, 4), "attempts": 1, "cached": False,
                "usage": {"prompt_tokens": None, "completion_tokens": None}}

    def ping(self) -> dict:
        return {"models": ["mock"], "latency_s": 0.0}


def make_llm(cfg_llm: dict, cache_path=None):
    if cfg_llm.get("backend", "openai") == "mock":
        return MockLLM(cfg_llm, cache_path)
    return LLMClient(cfg_llm, cache_path)
