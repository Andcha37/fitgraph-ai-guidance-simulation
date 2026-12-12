"""M08 Observation h (R6-M).

Input:  actual events (M05), the state at the right time (body measurement: start of Monday, before the day's step),
        CRN for measurement error, the FitGraph record contract
Output: FitGraph records in the world's ObservedStore (complete logging), record-based e1RM, evaluation-only test values
Code:   recording (`rec` of the former simulate_world), weekly BIA measurement (Looney 2024 SDs, pp.BIA_SD),
        `record_e1rm`, `_rows`, `_direct_ex`, `standard_test` (moved from fg_reset_engine; re-exported there).
Measurement error never changes the state. Records keep the time stamps of the actual events.
"""
from __future__ import annotations

import collections
import math
from datetime import datetime, timedelta

import numpy as np

import behaviour_v2 as bv
import fg_reset_physio as fp
import observation_model as om
import p3_005_params as pp

TEST_WEEKS = (0, 13, 26, 39, 52)
TEST_CV = 0.042                  # Grgic 2020: median test-retest CV of the 1RM test (32 studies); range 0.005-0.121


class Recorder:
    """The world's FitGraph record: every actual event is recorded (log_prob = 1); `events` counts rows per table."""

    def __init__(self, keep_events: bool):
        self.store = bv.ObservedStore()
        self.events = collections.Counter()
        self.ev_rows = [] if keep_events else None

    def rec(self, table: str, row: dict, key):
        self.events[(table, "true")] += 1
        self.store.add(table, row)                                   # complete recording (every person uses FitGraph)
        if self.ev_rows is not None:
            self.ev_rows.append(dict(table=table, **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()}))

    def leak_max_seconds(self) -> float:
        return max(((mx - b).total_seconds() for b, mx in self.store.access_log), default=-1.0)


def body_measurement(now: datetime, day: int, x: np.ndarray, W_now: float, crn: bv.CRN) -> dict:
    """Monday 07:00 BIA record of weight, SMM and fat mass with measurement error (Looney 2024)."""
    sd = pp.BIA_SD
    return dict(measured_at=now + timedelta(hours=7), weight_kg=round(W_now + sd["W"] * crn.z("obsE", day, "wt"), 1),
                skeletal_muscle_kg=round(float(x[fp.I_M]) + sd["SMM"] * crn.z("obsE", day, "smm"), 1),
                body_fat_kg=round(float(x[0]) + sd["FM"] * crn.z("obsE", day, "fat"), 1), measurement_method="bia")


def _rows(store: bv.ObservedStore, table: str, a: datetime, b: datetime) -> list[dict]:
    """Recorded rows in [a, b) read for evaluation after the window (not a decision; not in the access log)."""
    f = bv.TS_FIELD[table]
    return [r for r in store.rows[table] if a <= r[f] < b]


def _direct_ex(lift: str) -> str:
    return f"barbell_{'bench_press' if lift == 'bench' else 'back_squat' if lift == 'squat' else 'deadlift'}"


def record_e1rm(store: bv.ObservedStore, a: datetime, b: datetime) -> dict:
    """Primary outcome (1st report): best Epley e1RM of recorded eligible working sets of each direct lift in [a, b).
    status: ok | not_performed (no set of the lift) | not_evaluable (sets, none eligible: FitGraph S03, 1-10 reps, load > 0).
    Missing stays None: never latent strength, never 0, never a generated test set."""
    out = {}
    sets = _rows(store, "WorkoutSet", a, b)
    for l in fp.LIFTS:
        ex = _direct_ex(l)
        ss = [s for s in sets if s["exercise"] == ex and s["set_type"] == "working"]
        v = om.weekly_best_e1rm(ss) if ss else None
        st = "not_performed" if not ss else ("ok" if v is not None else "not_evaluable")
        out[l] = dict(value=v, status=st, n_sets=len(ss), window=[a.isoformat(), b.isoformat()])
    return out


def standard_test(R: dict, idx: int, seed: int, world: str, cv: float = TEST_CV, shared: bool = False, weeks=TEST_WEEKS) -> dict:
    """S3 evaluation-only standardised test (docs/fg_reset_001_s3_prereg.md S3-1). Reads latent S_j at days 7k of the stored
    trajectory and adds mean-preserving lognormal test-retest noise; never touches the run, the store or the DB.
    Returns {lift: {week: value or None (day not reached)}} and Delta = T_52 - T_0."""
    if cv < 0:
        raise ValueError("cv >= 0")
    crn = bv.CRN(seed, idx)
    sig = math.sqrt(math.log1p(cv * cv))
    tr = R["traj"]
    out = {}
    for j, l in enumerate(fp.LIFTS):
        vals = {}
        for k in weeks:
            d = 7 * k
            if d >= len(tr):
                vals[k] = None
                continue
            z = crn.z("eval_test", l, k) if shared else crn.z("eval_test", world, l, k)
            vals[k] = float(tr[d, fp.I_S][j]) * math.exp(sig * z - 0.5 * sig * sig)
        a, b = vals.get(weeks[0]), vals.get(weeks[-1])
        out[l] = dict(values=vals, delta=(b - a) if (a is not None and b is not None) else None)
    return out
