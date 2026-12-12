"""FG-RESET-001-R6-M: refactoring equivalence fingerprints (docs/fg_reset_001_r6m_prereg.md section 3).

Captures, for the first 10 demo persons with a successful set-up, 364 days, worlds 0 / A / B (mock Guidance), under the S2
and S1 references, a canonical fingerprint of every stage:
  weekly  Analytics evidence (mock + insight), revised planned frequency, base / self / Guidance-applied plans,
          Guidance items, execution probability of the week
  daily   event rows of all tables, store queries (table, bound, rows returned), u_log, trajectory
  run     decisions, adherence evaluations, weekly records, diagnostics, integrity, record / latent outcomes, gate, provenance
Floats are serialised by repr and arrays by bytes, so 'equal' means bitwise equal.

The traces come from wrappers around the existing behaviour_v2 functions and ObservedStore.query (module-attribute calls),
so the same capture runs before and after the refactoring without touching the engine.

Usage: py -3.13 src/fg_r6_equivalence.py baseline | compare | knhanes-baseline | knhanes-compare
Demo outputs (synthetic, committed): calibration/fg_r6_refactor_baseline.json, calibration/fg_r6_refactor_equivalence.json.
KNHANES outputs (local only, git-ignored): results/fg_reset/fg_r6_equiv_knhanes_*.json (hashes only; only PASS / FAIL is reported).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

ROOT = fe.ROOT
OUT_BASE = os.path.join(ROOT, "calibration", "fg_r6_refactor_baseline.json")
OUT_EQ = os.path.join(ROOT, "calibration", "fg_r6_refactor_equivalence.json")
OUT_KN = os.path.join(ROOT, "results", "fg_reset", "fg_r6_equiv_knhanes_{}.json")
SEED = fc.SEED
N_PERSONS = 10
N_TRY = 40
WORLDS = ("0", "A", "B")
REFS = ("s2", "s1")
TRACED = ("mock_analytics", "insight_from_mock", "revise_standard", "base_plan", "self_plan", "mock_guidance", "apply_guidance",
          "p_exec_week")


# ------------------------------------------------------------------ canonical serialisation
def canon(o):
    if isinstance(o, (bool, type(None), str, int)) and not isinstance(o, np.integer):
        return o
    if isinstance(o, (float, np.floating)):
        return "f:" + repr(float(o))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return "a:" + str(o.dtype) + str(o.shape) + ":" + hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest()
    if isinstance(o, (_dt.datetime, _dt.date)):
        return "t:" + o.isoformat()
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {"__dc__": type(o).__name__, **{f.name: canon(getattr(o, f.name)) for f in dataclasses.fields(o)}}
    if isinstance(o, dict):
        return {"__d__": sorted(([canon_key(k), canon(v)] for k, v in o.items()), key=lambda kv: kv[0])}
    if isinstance(o, (list, tuple)):
        return [canon(v) for v in o]
    if isinstance(o, (set, frozenset)):
        return sorted(repr(canon(v)) for v in o)
    return "r:" + type(o).__name__ + ":" + repr(o)


def canon_key(k):
    return json.dumps(canon(k), sort_keys=True)


def h(o) -> str:
    return hashlib.sha256(json.dumps(canon(o), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ tracing
class Tracer:
    def __init__(self):
        self.log = {k: [] for k in TRACED}
        self.queries = []
        self._orig = {}

    def __enter__(self):
        for name in TRACED:
            f = getattr(bv, name)
            self._orig[name] = f

            def wrap(*a, __f=f, __n=name, **k):
                out = __f(*a, **k)
                self.log[__n].append(out)
                return out
            setattr(bv, name, wrap)
        q = bv.ObservedStore.query
        self._orig["query"] = q

        def query(store, table, before, after=None, ts_field=None, __q=q):
            out = __q(store, table, before, after, ts_field)
            self.queries.append((table, before, after, ts_field, len(out)))
            return out
        bv.ObservedStore.query = query
        return self

    def __exit__(self, *exc):
        for name in TRACED:
            setattr(bv, name, self._orig[name])
        bv.ObservedStore.query = self._orig["query"]
        return False


def run_one(P, i, world, sym, beh) -> dict:
    with Tracer() as t:
        try:
            R = fe.simulate_world(P, i, world, sym, beh, SEED, days=fe.DAYS, keep_events=True)
            err = None
        except Exception as e:                                       # a raised error is part of the behaviour
            R, err = None, f"{type(e).__name__}: {e}"
    fp_ = {f"trace:{k}": h(v) for k, v in t.log.items()}
    fp_["trace:queries"] = h(t.queries)
    fp_["counts"] = {k: len(v) for k, v in t.log.items()} | {"queries": len(t.queries)}
    if err is not None:
        fp_["error"] = err
        return fp_
    for k, v in R.items():
        fp_[f"out:{k}"] = h(v)
    fp_["summary"] = dict(status=R["status"], days=R["days_completed"], events=sum(R["events"].values()),
                          decisions=len(R["decisions"]), evaluations=len(R["item_evaluations"]))
    return fp_


def reference(name):
    return {"s2": fe.s2_reference, "s1": fe.s1_reference}[name]()


def capture(source="demo") -> dict:
    out, t0 = {}, time.time()
    pop = None
    if source == "knhanes":
        import fg_s3_population as kp
        pop, nut = kp.knhanes_population(N_TRY, SEED)
        opl = json.load(open(fe.OPL))["fits"]
    for ref in REFS:
        sym, beh = reference(ref)
        runs, i = {}, 0
        while len(runs) < N_PERSONS and i < N_TRY:
            if pop is None:
                P, info = c2.setup(i, sym, beh, n=N_TRY)
            else:
                P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            if P is not None:
                runs[str(i)] = {"setup": h({k: v for k, v in P.items() if k not in ("model",)}) + "|" + h(info),
                                **{w: run_one(P, i, w, sym, beh) for w in WORLDS}}
            i += 1
        out[ref] = runs
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(source=source, seed=SEED, persons=N_PERSONS, worlds=list(WORLDS), refs=list(REFS), days=fe.DAYS, code_head=head,
                seconds=round(time.time() - t0, 1), runs=out)


def compare(a: dict, b: dict) -> dict:
    diffs, n = [], 0
    for ref, runs in a["runs"].items():
        if set(runs) != set(b["runs"].get(ref, {})):
            diffs.append(dict(ref=ref, what="person set differs"))
            continue
        for p, rr in runs.items():
            n += 1
            if rr["setup"] != b["runs"][ref][p]["setup"]:
                diffs.append(dict(ref=ref, person=p, stage="setup"))
            for w in WORLDS:
                x, y = rr[w], b["runs"][ref][p][w]
                for k in sorted(set(x) | set(y)):
                    if x.get(k) != y.get(k):
                        diffs.append(dict(ref=ref, person=p, world=w, stage=k))
    return dict(persons_compared=n, runs_compared=n * len(WORLDS), stages_per_run=None, differences=diffs, equal=not diffs)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "compare"
    if cmd == "baseline":
        r = capture()
        json.dump(r, open(OUT_BASE, "w"), indent=1)
        print("baseline", r["code_head"], r["seconds"], "s")
    elif cmd == "compare":
        base = json.load(open(OUT_BASE))
        r = capture()
        c = compare(base, r)
        c["stages_per_run"] = len(next(iter(next(iter(r["runs"].values())).values()))["A"])
        res = dict(baseline_head=base["code_head"], compared_head=r["code_head"], criterion="bitwise (canonical repr / bytes)",
                   seconds=r["seconds"], **c)
        json.dump(res, open(OUT_EQ, "w"), indent=1)
        print("equal" if c["equal"] else "DIFFERENT", c["runs_compared"], "runs;", len(c["differences"]), "differences")
        for d in c["differences"][:20]:
            print(" ", d)
    elif cmd in ("knhanes-baseline", "knhanes-compare"):
        os.makedirs(os.path.dirname(OUT_KN), exist_ok=True)
        r = capture("knhanes")
        if cmd == "knhanes-baseline":
            json.dump(r, open(OUT_KN.format("baseline"), "w"))
            print("knhanes baseline captured")
        else:
            c = compare(json.load(open(OUT_KN.format("baseline"))), r)
            json.dump(dict(compared_head=r["code_head"], equal=c["equal"], n_differences=len(c["differences"]), runs=c["runs_compared"]),
                      open(OUT_KN.format("compare"), "w"))
            print("knhanes", "PASS" if c["equal"] else "FAIL", c["runs_compared"], "runs")
