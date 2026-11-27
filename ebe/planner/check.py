"""Check the LLM server end to end: list models, one planner call, one self-check call.

    python -m ebe.planner.check --config configs/pilot.yaml [--n 3]

Prints the parsed JSON, latency and token counts, and whether the output passed the
schema (it uses the same code path as the runner, but bypasses the cache).
"""
from __future__ import annotations

import argparse
import json

from ebe.config import CF_KEYS, load_config
from ebe.data import candidate_situations, load_dataset, split
from ebe.planner.llm_client import make_llm, validate_plan, validate_selfcheck
from ebe.planner.prompts import (PLAN_SCHEMA, SELFCHECK_SCHEMA, planner_messages,
                                 selfcheck_messages)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=2, help="number of test situations")
    ap.add_argument("--show-prompt", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    llm = make_llm(cfg["llm"], cache_path=None)
    print("server:", llm.ping())
    df = load_dataset(cfg["dataset"])
    _, te = split(df, **cfg["split"])
    sits = candidate_situations(te)[: a.n]
    for i, s in enumerate(sits):
        msgs = planner_messages(s)
        if a.show_prompt and i == 0:
            for m in msgs:
                print(f"--- {m['role']} ---\n{m['content']}\n")
        r = llm.chat_json(msgs, PLAN_SCHEMA, "plan", seed=100 + i, validator=validate_plan)
        print(f"\n=== situation {s['situation_id']} (violated {s['violated']}) ===")
        print("planner ok:", r["ok"], "| latency s:", r.get("latency_s"), "| attempts:", r.get("attempts"),
              "| tokens:", r.get("usage"), "| finish:", r.get("finish_reason"))
        if not r["ok"]:
            print("errors:", r.get("errors"))
            continue
        print(json.dumps(r["parsed"], indent=1, ensure_ascii=False))
        if r.get("reasoning"):
            print("!! reasoning content present -> thinking is ON; set enable_thinking: false")
        c = llm.chat_json(selfcheck_messages(s, r["parsed"]), SELFCHECK_SCHEMA, "selfcheck", seed=200 + i,
                          validator=validate_selfcheck)
        print("self-check ok:", c["ok"], "| latency s:", c.get("latency_s"))
        print(json.dumps(c.get("parsed"), indent=1, ensure_ascii=False) if c["ok"] else c.get("errors"))
        print("plan values:", [r["parsed"][k] for k in CF_KEYS])


if __name__ == "__main__":
    main()
