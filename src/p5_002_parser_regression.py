"""FG-P5-002 (C-F4c): offline re-parse of the 21 stored live Guidance items (FG-P5-001b) with parser v2.

No LLM call: the stored items, the stored self-plan and the stored observed reference of each week are re-used.
Output: results/p5_002/parser_regression.json (local; the items are LLM text about an artificial non-KNHANES person).
"""
from __future__ import annotations

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import guidance_parser as gp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "p5_001b_live", "live", "report.json")
OUT = os.path.join(ROOT, "results", "p5_002", "parser_regression.json")


def run(src: str = SRC) -> dict:
    rep = json.load(open(src, encoding="utf-8"))
    rows, targets = [], []
    old_targets = sum(len(g.get("parsed") or []) for g in rep["guidance"])
    for g in rep["guidance"]:
        ps = g["plan_self"]
        plan = bv.WeekPlan(train_days=list(ps["train_days"]), sets=dict(ps["sets"]),
                           reps_target=dict(ps.get("reps_target") or {}), rest_s=dict(ps.get("rest_s") or {}))
        ref = dict(g["reference"])
        ref["last_set"] = g.get("last_set") or {}
        ref.setdefault("as_of", g.get("today"))
        out, log = gp.parse_items(g["items"], plan, ref, g["week"])
        for l in log:
            rows.append(dict(week=g["week"], **l))
        for o in out:
            targets.append(dict(week=g["week"], target_var=o["target_var"], value=o["value"], unit=o["unit"],
                                reference=o["reference"], source_item_id=o["source_item_id"]))
    cov = collections.Counter(r["reason"] for r in rows)
    res = dict(source=os.path.relpath(src, ROOT), parser_version=gp.PARSER_VERSION, n_items=len(rows),
               coverage=dict(cov), n_targets_v2=len(targets), n_targets_v1=old_targets,
               items_with_target=sum(1 for r in rows if r["mapped"] > 0), log=rows, targets=targets, llm_calls=0)
    return res


def main() -> int:
    res = run()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("n_items", "coverage", "items_with_target", "n_targets_v1", "n_targets_v2")}, indent=1))
    for t in res["targets"]:
        print(t["week"], t["target_var"], t["value"], t["unit"], "ref", t["reference"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
