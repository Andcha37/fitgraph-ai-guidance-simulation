"""FG-RESET-001 pre-main step 3 (S3) checks and pilots (docs/fg_reset_001_s3_prereg.md S3-3, S3-4).

Checks T1-T4 on the demo population (committed: calibration/fg_s3_checks.json). Pilots: S2 reference, mock Guidance,
364 days, first 40 indices of (i) the demo population (committed: calibration/fg_s3_pilot_demo.json) and (ii) the local
KNHANES population (aggregates only, written to results/fg_reset/fg_s3_pilot_knhanes.json, git-ignored; per-pair values
are never written or printed).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_checks as c2  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_s3_checks.json")
OUT_DEMO = os.path.join(ROOT, "calibration", "fg_s3_pilot_demo.json")
OUT_KN = os.path.join(ROOT, "results", "fg_reset", "fg_s3_pilot_knhanes.json")
SEED = fc.SEED
N_TRY = 40
OUTS = c2.OUTS
Z975 = 1.959963984540054
CV_RANGE = (0.005, 0.121)


def _J(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ checks
def _ev_hash(R) -> str:
    import hashlib
    return hashlib.sha256(repr(sorted((repr(k), repr(v)) for k, v in R["events"].items())).encode()).hexdigest()

def t1_contract(days=91) -> dict:
    sym, beh = fe.s2_reference()
    i, P = _first_demo(sym, beh)
    out = {}
    for w in ("A", "B"):
        R1 = fe.simulate_world(P, i, w, sym, beh, SEED, days=days, keep_events=True)
        h_traj, h_ev = R1["traj_hash"], _ev_hash(R1)
        fe.standard_test(R1, i, SEED, w)
        fe.standard_test(R1, i, SEED, w, cv=0.121, shared=True)
        R2 = fe.simulate_world(P, i, w, sym, beh, SEED, days=days, keep_events=True)
        out[w] = dict(traj_equal=R2["traj_hash"] == h_traj and R1["traj_hash"] == h_traj,
                      events_equal=_ev_hash(R2) == h_ev)
    return dict(worlds=out, ok=all(v["traj_equal"] and v["events_equal"] for v in out.values()))


def t2_formula(n=100_000) -> dict:
    tr = np.zeros((365, fp.N_STATE))
    tr[:, fp.I_S] = [60.0, 80.0, 100.0]
    R = dict(traj=tr)
    ratios = []
    for i in range(n):
        t = fe.standard_test(R, i, SEED, "A", weeks=(0,))
        ratios.append(t["bench"]["values"][0] / 60.0)
    r = np.array(ratios)
    mcse = r.std(ddof=1) / math.sqrt(n)
    cv_hat = r.std(ddof=1) / r.mean()
    one = fe.standard_test(R, 7, SEED, "A", weeks=(0,))["squat"]["values"][0]
    sig = math.sqrt(math.log1p(fe.TEST_CV ** 2))
    z = fe.bv.CRN(SEED, 7).z("eval_test", "A", "squat", 0)
    exact = 80.0 * math.exp(sig * z - 0.5 * sig * sig)
    return dict(n=n, mean_ratio=float(r.mean()), mcse=float(mcse), mean_ok=abs(r.mean() - 1) <= 3 * mcse,
                cv_hat=float(cv_hat), cv_target=fe.TEST_CV, cv_ok=abs(cv_hat / fe.TEST_CV - 1) <= 0.01,
                single_value_abs_err=abs(one - exact), ok=bool(abs(r.mean() - 1) <= 3 * mcse and abs(cv_hat / fe.TEST_CV - 1) <= 0.01 and abs(one - exact) < 1e-12))


def t3_crn() -> dict:
    tr = np.zeros((365, fp.N_STATE))
    tr[:, fp.I_S] = [60.0, 80.0, 100.0]
    R = dict(traj=tr)
    a1, a2 = fe.standard_test(R, 3, SEED, "A"), fe.standard_test(R, 3, SEED, "A")
    b = fe.standard_test(R, 3, SEED, "B")
    sa, sb = fe.standard_test(R, 3, SEED, "A", shared=True), fe.standard_test(R, 3, SEED, "B", shared=True)
    same = a1 == a2
    differ = all(a1[l]["values"][k] != b[l]["values"][k] for l in fp.LIFTS for k in fe.TEST_WEEKS)
    shared_eq = sa == sb
    return dict(repeat_equal=same, worlds_differ=differ, shared_equal=shared_eq, ok=same and differ and shared_eq)


def _first_demo(sym, beh):
    for i in range(N_TRY):
        P, info = c2.setup(i, sym, beh, n=N_TRY)
        if P is not None:
            return i, P
    raise RuntimeError("no demo person")


# ------------------------------------------------------------------ pilot
def _pair(i, P, sym, beh, days):
    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True)
    B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, keep_events=True)
    ok = A["status"] == "completed" and B["status"] == "completed" and A["days_completed"] == days and B["days_completed"] == days
    r = dict(ok=ok, lifts=list(P["traits"].lifts_done), sex=P["traits"].sex,
             latent={k: B["outcomes"][k] - A["outcomes"][k] for k in OUTS})
    for tag, kw in (("test", {}), ("test_shared", dict(shared=True)), ("test_cv_lo", dict(cv=CV_RANGE[0])), ("test_cv_hi", dict(cv=CV_RANGE[1]))):
        ta, tb = fe.standard_test(A, i, SEED, "A", **kw), fe.standard_test(B, i, SEED, "B", **kw)
        r[tag] = {l: (tb[l]["delta"] - ta[l]["delta"]) if (ta[l]["delta"] is not None and tb[l]["delta"] is not None) else None for l in fp.LIFTS}
    r["record"] = {l: (B["primary_e1rm"][l]["value"] - A["primary_e1rm"][l]["value"])
                   if (A["primary_e1rm"][l]["value"] is not None and B["primary_e1rm"][l]["value"] is not None) else None for l in fp.LIFTS}
    return r


def _agg(v):
    v = [x for x in v if x is not None]
    n = len(v)
    if n < 2:
        return dict(n=n)
    a = np.array(v, float)
    sd = float(a.std(ddof=1))
    lo, hi = (math.sqrt((n - 1) * sd * sd / chi2.ppf(0.975, n - 1)), math.sqrt((n - 1) * sd * sd / chi2.ppf(0.025, n - 1)))
    return dict(n=n, mean=float(a.mean()), sd=sd, sd_ci95=[lo, hi], median=float(np.median(a)), q10=float(np.quantile(a, 0.1)),
                q90=float(np.quantile(a, 0.9)), share_zero=float(np.mean(np.abs(a) < 1e-9)),
                n_pairs_formula="(2 z SD / w)^2", z=Z975)


def pilot(source: str, days=fe.DAYS) -> dict:
    t0 = time.time()
    sym, beh = fe.s2_reference()
    if source == "knhanes":
        import fg_s3_population as kp
        pop, nut = kp.knhanes_population(N_TRY, SEED)
        opl = json.load(open(fe.OPL))["fits"]
        setup = lambda i: fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
    else:
        setup = lambda i: c2.setup(i, sym, beh, n=N_TRY)
    rows, fails = [], {}
    for i in range(N_TRY):
        P, info = setup(i)
        if P is None:
            k = str(info.get("failure"))
            fails[k] = fails.get(k, 0) + 1
            continue
        rows.append(_pair(i, P, sym, beh, days))
    done = [r for r in rows if r["ok"]]
    out = dict(source=source, persons_tried=N_TRY, setup_failures_by_reason=fails, pairs_initialised=len(rows), pairs_completed=len(done),
               model_label=beh.model_label, guidance="mock_test_only", days=days,
               latent={k: _agg([r["latent"][k] for r in done]) for k in OUTS})
    for tag in ("test", "test_shared", "test_cv_lo", "test_cv_hi", "record"):
        out[tag] = {l: _agg([r[tag][l] for r in done]) for l in fp.LIFTS}
    out["lift_in_repertoire"] = {l: sum(l in r["lifts"] for r in done) for l in fp.LIFTS}
    out["sex_counts"] = {s: sum(r["sex"] == s for r in done) for s in ("M", "F")}
    out["seconds"] = time.time() - t0
    return out


def main():
    res = dict(T1=t1_contract(), T2=t2_formula(), T3=t3_crn())
    res["ok"] = all(res[k]["ok"] for k in ("T1", "T2", "T3"))
    json.dump(res, open(OUT, "w"), indent=1, default=_J)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "checks"
    if cmd == "checks":
        r = main()
        print(json.dumps(r, indent=1, default=_J))
    elif cmd == "demo":
        o = pilot("demo")
        json.dump(o, open(OUT_DEMO, "w"), indent=1, default=_J)
        print("demo done", o["pairs_completed"], round(o["seconds"]))
    elif cmd == "knhanes":
        o = pilot("knhanes")
        os.makedirs(os.path.dirname(OUT_KN), exist_ok=True)
        json.dump(o, open(OUT_KN, "w"), indent=1, default=_J)
        print("knhanes done", o["pairs_completed"], round(o["seconds"]))
