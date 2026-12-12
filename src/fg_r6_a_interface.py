"""FG-RESET-001-R6-M M5 step 7 (docs/fg_reset_001_r6m_step7_prereg.md section 1): the real FitGraph Analytics on A-world records,
Monday by Monday. Run with the FitGraph backend interpreter:

    <backend>/.venv/Scripts/python.exe src/fg_r6_a_interface.py

Isolated DB `fitgraph_research_sim` (dropped and re-migrated), mock providers forced and API keys blanked (fitgraph_adapter);
the service code is imported only. For each person: before Monday k the rows with engine time stamp (behaviour_v2.TS_FIELD)
in [Monday k-1, Monday k) are written, then build_training_evidence(today = Monday k) is called. Only the evidence parts that
behaviour_v2.insight_from_evidence reads are kept. Output: results/fg_reset/r6_a_interface_evidence.json (local, synthetic).
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fitgraph_adapter as fa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT = os.path.join(ROOT, "results", "fg_reset", "r6_a_interface_events.json.gz")
OUT = os.path.join(ROOT, "results", "fg_reset", "r6_a_interface_evidence.json")


def _keep(ev: dict) -> dict:
    an = (ev or {}).get("analyses") or {}
    tv = ((an.get("training_volume") or {}).get("results") or {})
    sl = ((an.get("sleep_records") or {}).get("results") or {})
    return dict(analyses=dict(training_volume=dict(results=dict(weeks=tv.get("weeks") or [])),
                              sleep_records=dict(results=dict(sleep_avg_min_7d=sl.get("sleep_avg_min_7d")))))


def main():
    url = fa._env_isolated()
    db_info = fa._prepare_db(url)
    svc = subprocess.run(["git", "-C", fa.BACKEND, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    from app.core.db import session_factory
    from app.analytics.evidence_snapshot import build_training_evidence

    with gzip.open(EXPORT, "rt", encoding="utf-8") as f:
        ex = json.load(f)
    t0 = datetime.fromisoformat(ex["t0"])
    ts = ex["ts_field"]
    db = session_factory()()
    out = dict(isolation=dict(database=db_info["database"], service_worktree_clean=(svc == ""), provider="mock (forced)", paid_calls=0),
               persons={}, write_stats={})
    for p in ex["persons"]:
        user = fa.create_user(db, f"r6-a-{p['idx']:03d}@research.invalid")
        rows = p["rows"]
        weeks, written = {}, collections_counter()
        n_weeks = ex["days"] // 7
        for k in range(1, n_weeks):
            a, b = t0 + timedelta(days=7 * (k - 1)), t0 + timedelta(days=7 * k)
            part = [r for r in rows if a <= datetime.fromisoformat(r[ts[r["table"]]]) < b]
            st = fa.add_rows(db, user, part)
            for t, c in st["written"].items():
                written[t] = written.get(t, 0) + c
            written["dropped_unmapped_exercise"] = written.get("dropped_unmapped_exercise", 0) + st["dropped_unmapped_exercise"]
            try:
                ev = build_training_evidence(db, user, today=b.date())
                weeks[str(k)] = dict(evidence=_keep(ev))
            except Exception as e:                       # reported, never replaced
                db.rollback()
                weeks[str(k)] = dict(evidence=None, error=f"{type(e).__name__}: {str(e)[:150]}")
        out["persons"][str(p["idx"])] = dict(evidence=weeks)
        out["write_stats"][str(p["idx"])] = dict(rows_in=len([r for r in rows if datetime.fromisoformat(r[ts[r["table"]]]) < t0 + timedelta(days=7 * (n_weeks - 1))]),
                                                 written=written)
        print("person", p["idx"], "done", flush=True)
    db.close()
    json.dump(out, open(OUT, "w"), indent=1, default=str)
    print("evidence written; service worktree clean:", svc == "")


def collections_counter():
    return {}


if __name__ == "__main__":
    main()
