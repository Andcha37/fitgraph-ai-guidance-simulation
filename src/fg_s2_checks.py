"""FG-RESET-001 pre-main step 2 (S2) checks and pilot (docs/fg_reset_001_s2_prereg.md S2-4 .. S2-6).

C1 closed form (strength gain decays as exp(-t / tau_S); invariant S / S0 = ((T + c) / c)^beta); C2 SMM decay under the Hall
coupling; C3 decay only on no-dose days; C4 tau = None == S1 (hash); C5 world 0 changes only through the new terms and B without
items == A; C6 R4 suite + DB / SHACL; C7 literature reproduction. Pilot: the same 10 pairs x 364 days.
Outputs: calibration/fg_s2_checks.json, calibration/fg_s2_pilot.json. Mock Guidance; not FitGraph user effects.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r3_checks as c3  # noqa: E402
import fg_r4_checks as c4  # noqa: E402
import fg_r5_checks as c5  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import fg_reset_smm_shape as fs  # noqa: E402
import p3_005_params as pp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_s2_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_s2_pilot.json")
J = c4.J
TRAIN_WEEKS = 24                    # Grgic 9-24, Ogasawara 24; Encarnacao trainings mostly 8-24 weeks
OFF_WEEKS = (1, 3, 18, 20, 32, 41.5, 48)


@contextlib.contextmanager
def s2_in_r4_checks():
    old = c4.fe
    c4.fe = types.SimpleNamespace(**{k: getattr(fe, k) for k in dir(fe) if not k.startswith("__")})
    c4.fe.r4_reference = fe.s2_reference
    try:
        yield
    finally:
        c4.fe = old


def single_person(tau_S, tau_M, train_weeks=TRAIN_WEEKS, off_weeks=max(OFF_WEEKS)) -> dict:
    """Benito reference person (fg_reset_smm_shape.REF), R2 reference strength / SMM parameters, 3 sessions / week, intake
    matched to exercise energy while training, baseline intake when off. Strength dose: 3 x 3 sets per lift / week at the
    reference load class (w = 1)."""
    est = json.load(open(fe.R2_EST))
    ref = est["reference"]
    st = est["strength"]
    m, M0, EI_b, delta = fs.reference(ref["smm_shape"]["value"], ref["c_M"]["value"], ref["kappa"]["value"])
    beta = st["beta_median_arms"]
    m = dataclasses.replace(m, beta=np.array([beta] * 3), c=np.array([st["c_S"]] * 3), tau_S=tau_S, tau_M=tau_M,
                            M_ref=M0 if tau_M is not None else None)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    S0 = x[fp.I_S].copy()
    g = np.full(3, float(fp.dose_strength_r2(9.0)))           # w = 1 (reference load class), 9 sets / lift / week
    gM = est["smm_level"]["g_B"]
    minutes = fs.REF["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
    n_train = int(train_weeks * 7)
    n_all = n_train + int(math.ceil(off_weeks * 7))
    rows, res_max, inv_max = [], 0.0, 0.0
    for day in range(n_all):
        train = day < n_train and (day % 7) in fs.REF["sessions"]
        on = day < n_train
        bw = float(fp.body_weight(x[0], x[1], x[2], x[3]))
        E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
        u = dict(EI=EI_b + E_ex, CI=fs.REF["carb_share"] * EI_b, E_ex=E_ex, g=g if on else np.zeros(3), gM=gM if on else 0.0,
                 fP=1.0, delta=delta)
        x, dg = fp.step_day(m, x, u, day)
        res_max = max(res_max, abs(dg["energy_residual"]))
        inv = (x[fp.I_S] / S0) / (((x[fp.I_T] + m.c) / m.c) ** m.beta) - 1.0
        inv_max = max(inv_max, float(np.max(np.abs(inv))))
        rows.append(dict(day=day + 1, S=x[fp.I_S].tolist(), T=x[fp.I_T].tolist(), M=float(x[fp.I_M]), TM=float(x[fp.I_TM])))
    end = rows[n_train - 1]
    gS_end = end["S"][0] / S0[0] - 1.0
    gM_end = end["M"] - M0
    off = {}
    for w in OFF_WEEKS:
        k = int(round(w * 7))
        we = k / 7.0                                        # exact elapsed weeks on the daily grid
        r = rows[n_train - 1 + k]
        off[str(w)] = dict(weeks_exact=we, strength_retained=(r["S"][0] / S0[0] - 1.0) / gS_end,
                           strength_exp=math.exp(-we / tau_S) if tau_S else 1.0,
                           smm_retained=(r["M"] - M0) / gM_end if gM_end else None,
                           smm_exp=math.exp(-we / tau_M) if tau_M else 1.0, TM=r["TM"], T=r["T"][0])
    return dict(train_weeks=train_weeks, strength_gain_end=gS_end, smm_gain_end_kg=gM_end, off=off,
                strength_max_abs_err=max(abs(v["strength_retained"] - v["strength_exp"]) for v in off.values()),
                invariant_max_rel=inv_max, energy_residual_max=res_max)


def no_dose_only(n=8, days=364) -> dict:
    """C3: a strength / SMM decrease of the dose states happens only on days with g = 0 (g_M = 0)."""
    s2, b2 = fe.s2_reference()
    bad, n_dec_S, n_dec_M, n_days = [], 0, 0, 0
    for i in range(n):
        P, info = c3.setup(i, s2, b2, n=n)
        if P is None:
            continue
        for w in ("0", "A", "B"):
            R = fe.simulate_world(P, i, w, s2, b2, c5.SEED, days=days)
            tr, ul = R["traj"], R["u_log"]
            for d in range(min(len(ul), len(tr) - 1)):
                n_days += 1
                g = np.asarray(ul[d]["g"])
                dT = tr[d + 1, fp.I_T] - tr[d, fp.I_T]
                for j in range(3):
                    if dT[j] < -1e-12 and g[j] > 0:
                        bad.append((i, w, d, "S", j))
                    if dT[j] < -1e-12:
                        n_dec_S += 1
                dTM = tr[d + 1, fp.I_TM] - tr[d, fp.I_TM]
                if dTM < -1e-12 and ul[d]["gM"] > 0:
                    bad.append((i, w, d, "M"))
                if dTM < -1e-12:
                    n_dec_M += 1
    return dict(ok=not bad, violations=bad[:20], n_violations=len(bad), lift_days_with_decay=n_dec_S, days_with_smm_decay=n_dec_M,
                person_world_days=n_days)


def null_identity(n=8, days=364) -> dict:
    """C4: tau = None reproduces S1 (hash) in worlds 0 / A / B. C5: B without items == A under S2."""
    s1, b1 = fe.s1_reference()
    sn, bn = fe.s2_reference(tau_S=None, tau_M=None)
    s2, b2 = fe.s2_reference()
    same, sameBA, changed0, fails = [], [], [], []
    for i in range(n):
        P1, _ = c3.setup(i, s1, b1, n=n)
        Pn, info = c3.setup(i, sn, bn, n=n)
        P2, _ = c3.setup(i, s2, b2, n=n)
        if P1 is None or Pn is None or P2 is None:
            fails.append(dict(idx=i, failure=info.get("failure")))
            continue
        for w in ("0", "A", "B"):
            same.append(fe.simulate_world(P1, i, w, s1, b1, c5.SEED, days=days)["traj_hash"] ==
                        fe.simulate_world(Pn, i, w, sn, bn, c5.SEED, days=days)["traj_hash"])
        RA = fe.simulate_world(P2, i, "A", s2, b2, c5.SEED, days=days)
        RBe = fe.simulate_world(P2, i, "B", s2, b2, c5.SEED, days=days, guidance_fn=lambda *a: [])
        sameBA.append(RA["traj_hash"] == RBe["traj_hash"])
        R0s1 = fe.simulate_world(P1, i, "0", s1, b1, c5.SEED, days=days)
        R0s2 = fe.simulate_world(P2, i, "0", s2, b2, c5.SEED, days=days)
        changed0.append(dict(idx=i, events_equal=R0s1["events"] == R0s2["events"],
                             dS_bench=R0s2["outcomes"]["S_bench"] - R0s1["outcomes"]["S_bench"],
                             dSMM=R0s2["outcomes"]["SMM"] - R0s1["outcomes"]["SMM"]))
    return dict(tau_none_equals_S1=all(same), n=len(same), B_without_items_equal_A=all(sameBA), n_BA=len(sameBA),
                world0_vs_S1=changed0, failures=fails)


def reproduction(est, sp) -> dict:
    dt = est["detraining"]
    enc = {k: {str(t): r for t, r in v} for k, v in dt["tau_S"]["points"].items()}
    gr = dt["tau_M"]["grgic"]
    off = sp["off"]
    return dict(
        strength_vs_encarnacao={w: dict(model=off[w]["strength_retained"], chest=enc["chest"].get(w), leg=enc["leg"].get(w))
                                for w in ("20", "32", "48")},
        smm_vs_grgic={"18.0": dict(model=off["18"]["smm_retained"], observed=gr["18.0"]["point"]["retained"],
                                   ci=[gr["18.0"]["ci_lo"]["retained"], gr["18.0"]["ci_hi"]["retained"]]),
                      "41.5": dict(model=off["41.5"]["smm_retained"], observed=gr["41.5"]["point"]["retained"],
                                   ci=[gr["41.5"]["ci_lo"]["retained"], gr["41.5"]["ci_hi"]["retained"]])},
        three_weeks_off=dict(strength_lost_share=1 - off["3"]["strength_retained"], smm_lost_share=1 - off["3"]["smm_retained"],
                             muscle_loses_more=(1 - off["3"]["smm_retained"]) > (1 - off["3"]["strength_retained"]),
                             literature="Ogasawara 2012: 3 weeks off, CSA falls, strength kept; Correa: 12 weeks off, mass gain almost lost, strength +12 %"),
        note="tau_S / tau_M were fitted to these points (S2-3); only the SMM path under the Hall coupling and the 3-week contrast are not fitted")


def pilot_sets(est):
    dt, sh, ss = est["detraining"], est["smm_shape"], est["strength_scale"]
    rob = sh["scenario_roberts"]
    rct = ss["scenario_rct"]
    return {
        "no decay (tau = None, = S1)": dict(tau_S=None, tau_M=None),
        f"tau_S chest {dt['tau_S']['chest']:.1f}": dict(tau_S=dt["tau_S"]["chest"]),
        f"tau_S leg {dt['tau_S']['leg']:.1f}": dict(tau_S=dt["tau_S"]["leg"]),
        f"tau_M slow end {dt['tau_M']['slow_end']:.1f}": dict(tau_M=dt["tau_M"]["slow_end"]),
        f"c_M {rob['c_M']:.3f} (Roberts exact; kappa, alpha refit)": dict(smm_shape_par=rob["c_M"], k_M=rob["kappa"], alpha_P=rob["alpha_P"]),
        f"strength RCT scale (beta x {rct['beta_scale']:.3f}, c_S {rct['c_S']:.3f})": dict(beta_scale=rct["beta_scale"], c_S=rct["c_S"]),
    }


def pilot() -> dict:
    t0 = time.time()
    est = json.load(open(fe.S2_EST))
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS,
               note="model output under literature-synthesis parameters; not an effect of FitGraph on real users")
    s1, b1 = fe.s1_reference()
    s2, b2 = fe.s2_reference()
    out["gate_S2"] = fe.run_gate(s2, b2)
    out["S1_rerun"] = c4.scenario(s1, b1)
    out["S2_reference"] = c4.scenario(s2, b2)
    out["range_S2"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*fe.s2_reference(**o)))
                       for n, o in pilot_sets(est).items()}
    out["worlds_0_A_B_364d"] = c5.worlds(s2, b2, n=12, days=fe.DAYS)
    out["worlds_0_A_B_364d_S1"] = c5.worlds(s1, b1, n=12, days=fe.DAYS)
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=J)
    return out


def main():
    t0 = time.time()
    est = json.load(open(fe.S2_EST))
    tS, tM = est["detraining"]["tau_S"]["reference"], est["detraining"]["tau_M"]["reference"]
    sp = single_person(tS, tM)
    res = dict(C1_C2_single_person=sp, C1_pass=sp["strength_max_abs_err"] <= 1e-6 and sp["invariant_max_rel"] <= 1e-8,
               C2_energy_pass=sp["energy_residual_max"] <= 1e-6, single_person_no_decay=single_person(None, None),
               C3=no_dose_only(), C4_C5=null_identity(), C7=reproduction(est, sp))
    with s2_in_r4_checks():
        reg = c4.regression()
        res.update(S2_regression=reg, trace_sleep_caffeine=c4.trace_sleep_caffeine(), replay=c4.replay(), sample=c4.sample())
    s2, b2 = fe.s2_reference()
    res["S2_regression"]["reference"] = dict(tau_S=s2.tau_S, tau_M=s2.tau_M, beta_scale=s2.beta_scale, c_S=s2.c_S, c_M=s2.smm_shape_par,
                                             status={k: v for k, v in s2.status.items()})
    for k, f in (("db_shacl", "shacl.json"), ("db_reconcile", "reconcile.json")):     # fg_reset_shacl.py export_s2 / validate / reconcile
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
        print(json.dumps(dict(S2=p["S2_reference"]["B_minus_A"], S1=p["S1_rerun"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    elif len(sys.argv) > 1 and sys.argv[1] == "single":
        est = json.load(open(fe.S2_EST))
        print(json.dumps(single_person(est["detraining"]["tau_S"]["reference"], est["detraining"]["tau_M"]["reference"]), indent=1, default=J))
    else:
        r = main()
        print(json.dumps({k: r[k] for k in ("C1_pass", "C2_energy_pass", "C7")}, indent=1, default=J))
        print("C3", json.dumps({k: v for k, v in r["C3"].items() if k != "violations"}, default=J))
        print("C4_C5", json.dumps({k: v for k, v in r["C4_C5"].items() if k != "world0_vs_S1"}, default=J))
        print("null_A_equals_B", r["S2_regression"]["null_A_equals_B"], "db", r.get("db_shacl", {}).get("verdict"))
