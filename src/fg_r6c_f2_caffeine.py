"""FG-RESET-001-R6-C F2: caffeine event hour 'time_unknown' redrawn from the valid bins (own CRN stream).

Generates the same KNHANES 2,000 population (local parameters, same seed) twice: caffeine_time_unknown = 'keep' (earlier)
and 'redraw' (fixed), then compares. Aggregates only; no individual row leaves the machine.
  py -3.13 src/fg_r6c_f2_caffeine.py   -> calibration/fg_r6c_f2_caffeine.json
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_reset_engine as fe  # noqa: E402
import fg_r6c_checks as ck  # noqa: E402
import fg_s3_population as kp  # noqa: E402
import generate_population_v2 as g2  # noqa: E402

OUT = os.path.join(fe.ROOT, "calibration", "fg_r6c_f2_caffeine.json")
N = 2000
SEED = ck.SEED
BINS = ("00-06", "06-09", "09-12", "12-15", "15-18", "18-21", "21-24")


def _gen(mode):
    old = dict(g2.DEFAULT_SCENARIO)
    g2.DEFAULT_SCENARIO["caffeine_time_unknown"] = mode
    try:
        pop, nut = kp.knhanes_population(N, SEED)
    finally:
        g2.DEFAULT_SCENARIO.clear()
        g2.DEFAULT_SCENARIO.update(old)
    return pop, nut


def _events(pop):
    out = []
    for s in pop["caf_day_events"]:
        out.append(json.loads(s) if isinstance(s, str) else None)
    return out


def _bin(h):
    if h is None:
        return "time_unknown"
    for b in BINS:
        lo, hi = map(int, b.split("-"))
        if lo <= h < hi:
            return b
    return "out_of_range"


def _stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                q=[float(v) for v in np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])])


def main():
    import fg_s3_population  # noqa: F401
    cp = kp._load(kp.FILES["caffeine"])["scenarios"]["DOMESTIC_BREWED"]["params"]
    p_bins = cp["events"]["event_hour_bin_p"]
    pk, nut = _gen("keep")
    pr, _ = _gen("redraw")
    ek, er = _events(pk), _events(pr)
    other = [c for c in pk.columns if c != "caf_day_events" and c in pr.columns]
    diff_cols = [c for c in other if not pk[c].equals(pr[c])]
    miss_k = [i for i, e in enumerate(ek) if e and any(x["hour"] is None for x in e)]
    miss_r = [i for i, e in enumerate(er) if e and any(x["hour"] is None for x in e)]
    # per person: totals, counts, mg vectors and the events that had a valid hour before are kept
    same_total = all((a is None and b is None) or (a is not None and b is not None and len(a) == len(b)
                     and abs(sum(x["mg"] for x in a) - sum(x["mg"] for x in b)) < 1e-9) for a, b in zip(ek, er))
    kept_valid = True
    for i in miss_k:
        hk = sorted(x["hour"] for x in ek[i] if x["hour"] is not None)
        hr = sorted(x["hour"] for x in er[i])
        if any(min(abs(h - v) for v in hr) > 0 for h in hk):
            kept_valid = False
    unchanged_persons = [i for i in range(N) if i not in miss_k]
    same_unaffected = all(ek[i] == er[i] for i in unchanged_persons)
    nonconsumers_same = all(ek[i] == er[i] for i in range(N) if not ek[i])
    cnt = {m: collections.Counter(_bin(x["hour"]) for e in ev if e for x in e) for m, ev in (("keep", ek), ("redraw", er))}
    tot = {m: sum(c.values()) for m, c in cnt.items()}
    pu = p_bins.get("time_unknown", 0.0)
    expected = {b: p_bins[b] / (1 - pu) for b in p_bins if b != "time_unknown"}
    # set-up of all 2,000 under the reference (R6-C + E), keep vs redraw
    opl = json.load(open(fe.OPL))["fits"]
    sym, beh = fe.r6c4_reference("main", "E")
    setup = {}
    for m, pop in (("keep", pk), ("redraw", pr)):
        fails, ok = collections.Counter(), []
        for i in range(N):
            try:
                P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            except Exception as e:
                fails[f"exception:{type(e).__name__}"] += 1
                continue
            if P is None:
                fails[str(info.get("failure"))] += 1
                continue
            tr = P["traits"]
            ok.append((i, tr.sex, tr.age, tr.n0, tr.p_exec, tr.caffeine_mg, tr.caffeine_times_h, P["BW0"], P["M0"], tuple(P["S0"])))
        setup[m] = dict(persons=len(ok), failures=dict(fails), rows=ok)
    rk = {r[0]: r for r in setup["keep"]["rows"]}
    rr = {r[0]: r for r in setup["redraw"]["rows"]}
    both = sorted(set(rk) & set(rr))
    traits_same = sum(1 for i in both if rk[i] == rr[i])
    new = sorted(set(rr) - set(rk))
    out = dict(
        n=N, seed=SEED, source="KNHANES-derived local parameters (DOMESTIC_BREWED); aggregates only",
        rule="time_unknown redrawn from valid bins with P*(h) = P(h)/(1 - P(unknown)), uniform within the bin, own stream "
             "(child of the caffeine SeedSequence); assumption: recording of the time independent of the actual time",
        observed_bin_p=p_bins, conditional_bin_p=expected,
        persons_with_missing_hour=dict(keep=len(miss_k), redraw=len(miss_r)),
        other_population_columns_identical=not diff_cols, differing_columns=diff_cols,
        totals_and_counts_identical=same_total, previously_valid_hours_kept=kept_valid,
        unaffected_persons_identical=same_unaffected, nonconsumers_identical=nonconsumers_same,
        events_by_bin={m: dict(c) for m, c in cnt.items()},
        event_share_by_bin={m: {b: c[b] / tot[m] for b in sorted(c)} for m, c in cnt.items()},
        total_mg=dict(keep=_stats([sum(x["mg"] for x in e) for e in ek if e]), redraw=_stats([sum(x["mg"] for x in e) for e in er if e])),
        n_events=dict(keep=dict(collections.Counter(len(e) for e in ek if e)), redraw=dict(collections.Counter(len(e) for e in er if e))),
        consumers=dict(keep=sum(1 for e in ek if e), redraw=sum(1 for e in er if e)),
        setup={m: dict(persons=v["persons"], failures=v["failures"]) for m, v in setup.items()},
        setup_traits_identical_in_both=dict(persons=len(both), identical=traits_same),
        previously_failed_now_set_up=dict(n=len(new), of=len(miss_k), all_were_missing_hour=set(new) <= set(miss_k)),
    )
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print({k: out[k] for k in ("persons_with_missing_hour", "other_population_columns_identical", "totals_and_counts_identical",
                               "previously_valid_hours_kept", "unaffected_persons_identical", "nonconsumers_identical", "setup",
                               "setup_traits_identical_in_both", "previously_failed_now_set_up")})
    print(out["event_share_by_bin"], expected)


if __name__ == "__main__":
    main()
