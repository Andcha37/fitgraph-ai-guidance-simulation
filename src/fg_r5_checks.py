"""FG-RESET-001-R5 checks and offline pilot (docs/fg_reset_001_r5_prereg.md R5-7).

  REG       gate, CRN, null A = B, energy residual, kernels (R4 form) on the R5 reference
  TRACE / REPLAY / SAMPLE   the R4 checks re-run on the R5 reference (same functions)
  WORLDS    U_0 / U_A / U_B per domain on the same persons and CRN (world 0 = no Analytics response, no Guidance):
            A - 0 = tau_A of the model, B - A = tau_G of the model; compared with the literature contrasts
            (reproduction for the fitted quantities, check for the others)
  PILOT     10 pairs x 364 d (same persons / seed / CRN as R3 / R4): R4 vs R5, R5 changes one at a time on R4,
            uncertainty of the changed quantities; outcome statistics only over pairs whose two worlds completed 364 days
Unrestricted synthetic population only; mock Guidance (rule-based, not LLM). Outputs: calibration/fg_r5_checks.json,
calibration/fg_r5_pilot.json.
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_checks as c2  # noqa: E402
import fg_r3_checks as c3  # noqa: E402
import fg_r4_checks as c4  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r5_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_r5_pilot.json")
SEED = fc.SEED
OUTS = c2.OUTS
J = c4.J


@contextlib.contextmanager
def r5_in_r4_checks():
    """Run the R4 check functions unchanged on the R5 reference: their `fe.r4_reference` resolves to fe.r5_reference."""
    old = c4.fe
    c4.fe = types.SimpleNamespace(**{k: getattr(fe, k) for k in dir(fe) if not k.startswith("__")}, )
    c4.fe.r4_reference = fe.r5_reference
    try:
        yield
    finally:
        c4.fe = old


# ------------------------------------------------------------------ WORLDS 0 / A / B
BEH_KEYS = ("sessions_wk", "sets_wk", "reps_mean", "load_direct_mean", "kcal_d", "C_g_d", "P_g_d", "F_g_d", "sleep_h", "caffeine_mg_d",
            "caffeine_last_h", "exercises_per_session")


def _summary(r, days):
    b = c3.behaviour_summary(r, days)
    ev = r["event_rows"]
    ses = sum(1 for e in ev if e["table"] == "WorkoutSession")
    ex = len({(e["performed_at"].isoformat()[:10] if hasattr(e["performed_at"], "isoformat") else str(e["performed_at"])[:10], e["exercise"])
              for e in ev if e["table"] == "WorkoutSet"})
    b["exercises_per_session"] = ex / ses if ses else None
    return b


def worlds(sym=None, beh=None, n=60, days=182) -> dict:
    """Same persons, same CRN: world 0 (pi_0 only), A (pi_A), B (pi_A + mock Guidance). Weeks 1.. (week 0 has no Analytics)."""
    if sym is None:
        sym, beh = fe.r5_reference()
    rows, fails = [], []
    for i in range(n):
        P, info = c3.setup(i, sym, beh, n=n)
        if P is None:
            fails.append(dict(idx=i, failure=info.get("failure")))
            continue
        R = {w: fe.simulate_world(P, i, w, sym, beh, SEED, days=days, keep_events=True) for w in ("0", "A", "B")}
        if any(R[w]["status"] != "completed" for w in R):
            fails.append(dict(idx=i, status={w: R[w]["status"] for w in R}))
            continue
        rows.append({w: _summary(R[w], days) for w in R})
    diff = lambda a, b, k: [r[b][k] - r[a][k] for r in rows if r[a][k] is not None and r[b][k] is not None]
    return dict(persons=len(rows), failures=fails, days=days,
                level={w: {k: c3._stats([r[w][k] for r in rows]) for k in BEH_KEYS} for w in ("0", "A", "B")},
                tau_A={k: c3._stats(diff("0", "A", k)) for k in BEH_KEYS},
                tau_G={k: c3._stats(diff("A", "B", k)) for k in BEH_KEYS},
                guidance="mock_test_only (rule-based); B - A depends on the mock items, not on a study dose")


def literature_comparison(w: dict) -> dict:
    est = json.load(open(fe.R5_EST))
    t = est["psi_A"]["target"]["pooled_reference"]
    ev = est["tau_G_exercise"]
    nite = est["sleep"]["NITE"]["fitbit_tst_diff_min"]
    tA, tG = w["tau_A"], w["tau_G"]
    get = lambda d, k: d[k].get("mean")
    return {
        "sessions/week tau_A (fitted; reproduction)": dict(model=get(tA, "sessions_wk"), literature=t["random"],
                                                           lit_ci=(t["random"] - 1.96 * t["random_se"], t["random"] + 1.96 * t["random_se"]),
                                                           note="MC fit target over 26 weeks; here 182 days of the full engine"),
        "sessions/week tau_G (check)": dict(model_mock=get(tG, "sessions_wk"), model_study_like=ev["model"]["tau_G"],
                                            literature={k: v for k, v in ev["evidence_sessions_per_week"].items()}),
        "sleep h tau_A (fitted, boundary 0)": dict(model=get(tA, "sleep_h"), literature_min=nite, note="psi_A_sleep = 0: no sleep Analytics response"),
        "kcal / C / P / F tau_A (structural 0)": {k: get(tA, k) for k in ("kcal_d", "C_g_d", "P_g_d", "F_g_d")},
        "caffeine tau_A (structural 0)": {k: get(tA, k) for k in ("caffeine_mg_d", "caffeine_last_h")},
        "content tau_A (through frequency only)": {k: get(tA, k) for k in ("sets_wk", "reps_mean", "load_direct_mean", "exercises_per_session")},
    }


# ------------------------------------------------------------------ PILOT
def pilot_sets() -> tuple[dict, dict]:
    r5 = json.load(open(fe.R5_EST))
    ps, comp = r5["psi_A"], r5["nutrition"]["compensation"]
    single = {   # each R5 change alone on the R4 reference
        "Analytics rule 'exec_gap' + psi_A (R5)": dict(pi_A_rule=ps["selected_rule"], psi_A=ps["psi_A"]),
        "isocaloric compensation c (PROMISS)": dict(iso_compensation=comp["c"]),
        "psi_A_sleep NITE (boundary 0; = R4 value)": dict(psi_A_sleep=r5["sleep"]["psi_A_sleep"]),
    }
    unc = {      # changed quantities only, on the R5 reference
        f"psi_A lower bound ({ps['bounds']['psi']['lo']:.3f})": dict(psi_A=ps["bounds"]["psi"]["lo"]),
        "exec_gap without coasting branch": dict(pi_A_coast=False),
        "R4 rule 'discrepancy' at psi = 1 (its maximum)": dict(pi_A_rule="discrepancy", psi_A=1.0),
        f"c upper CI end ({comp['ci'][1]:.3f})": dict(iso_compensation=comp["ci"][1]),
        "c = 1 (exact isocaloric, R4)": dict(iso_compensation=1.0),
        f"psi_A_sleep upper end (capped {min(1.0, r5['sleep']['psi_hi']):.2f})": dict(psi_A_sleep=r5["sleep"]["psi_hi"]),
    }
    return single, unc


def pilot() -> dict:
    t0 = time.time()
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS,
               note="model output under literature-synthesis parameters; not an effect of FitGraph on real users")
    s4, b4 = fe.r4_reference()
    s5, b5 = fe.r5_reference()
    out["gate_R5"] = fe.run_gate(s5, b5)
    out["R4_reference_rerun"] = c4.scenario(s4, b4)
    out["R5_reference"] = c4.scenario(s5, b5)
    single, unc = pilot_sets()
    out["single_change_on_R4"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*fe.r4_reference(**o))) for n, o in single.items()}
    out["uncertainty_R5"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*fe.r5_reference(**o))) for n, o in unc.items()}
    out["worlds_0_A_B_364d"] = worlds(s5, b5, n=12, days=fe.DAYS)
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=J)
    return out


def regression() -> dict:
    with r5_in_r4_checks():
        r = c4.regression()
    sym, beh = fe.r5_reference()
    r["reference"] = dict(pi_A_rule=beh.pi_A_rule, psi_A=beh.psi_A, psi_A_sleep=beh.psi_A_sleep, iso_compensation=beh.iso_compensation,
                          J_eff_domain=beh.J_eff_domain, decomposition_domain=beh.decomposition_domain)
    return r


def main():
    t0 = time.time()
    res = dict(R5_regression=regression())
    with r5_in_r4_checks():
        res.update(trace_sleep_caffeine=c4.trace_sleep_caffeine(), replay=c4.replay(), sample=c4.sample())
    res["worlds_0_A_B"] = worlds()
    res["literature_comparison"] = literature_comparison(res["worlds_0_A_B"])
    for k, f in (("db_shacl", "shacl.json"), ("db_reconcile", "reconcile.json")):     # fg_reset_shacl.py export_r5 / validate / reconcile
        fp_ = os.path.join(ROOT, "results", "fg_reset", f)
        if os.path.exists(fp_):
            r = json.load(open(fp_, encoding="utf-8"))
            res[k] = {kk: v for kk, v in r.items() if kk != "db"}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1, default=J)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        p = pilot()
        print(json.dumps(dict(R5=p["R5_reference"]["B_minus_A"], R4=p["R4_reference_rerun"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    elif len(sys.argv) > 1:
        print(json.dumps(globals()[sys.argv[1]](), indent=1, default=J)[:20000])
    else:
        r = main()
        print(json.dumps({k: r[k] for k in ("R5_regression", "literature_comparison")}, indent=1, default=J)[:12000])
