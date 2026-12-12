"""FG-P3-006 C6 numbers for the results document (docs/validation_p3_006_prereg.md 3a): E8 reference trajectory for the
10 pilot persons, the cessation fixture (C6-D) with the new and the legacy lambda, Gardiner/MET60 values, and the implied
rep change of E1 (Craven strength-endurance comparison). Output: results/p5_003/c6.json (local)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import observation_model as om  # noqa: E402
import p3_005_calibration as c5  # noqa: E402
import p3_005_params as pp  # noqa: E402
import p3_006_paths as px  # noqa: E402
import pilot_engine as pe  # noqa: E402
import system_v3 as s3  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def e8_persons(n=10, seed=20261207):
    pop = pe.demo_population(n, seed)
    opl, lat = json.load(open(pe.OPL))["fits"], json.load(open(pe.LAT))
    zr = pe.residual_ranks(pop, opl)
    cfg, bp = pe.PhysioConfig(tau_M=26.0), bv.params_for("mid")
    out = []
    for i in range(n):
        P, info = pe.setup_person(pop.iloc[i].to_dict(), i, cfg, bp, seed, zr[i], opl, lat)
        if P is None:
            continue
        m = P["model"]
        m0 = copy.deepcopy(m)
        m0.strength = s3.StrengthLog(beta=m.strength.beta, c=m.strength.c, V_ref=m.strength.V_ref)
        u = dict(EI=P["EI_b"], CI=info["carb_share"] * P["EI_b"], E_ex=info["E_ex_ref_kJ"], delta=P["delta_base"], g=np.ones(3), gM=1.0)
        r = {}
        for name, mm in (("a0", m0), ("a23", m)):
            sol = solve_ivp(s3.rhs, (0, 364), P["x0"], t_eval=[91, 182, 364], rtol=1e-9, atol=1e-11, args=(u, mm))
            r[name] = sol.y[s3.I_S]
        out.append(dict(pid=info["pid"], max_abs_ratio_dev=float(np.max(np.abs(r["a23"] / r["a0"] - 1)))))
    return out


def cessation(lam):
    tau, kM = 26.0, json.load(open(os.path.join(ROOT, "calibration", "p3_005_kM.json")))["k_M_by_tau"]["26"]
    m, M0, EI_b, delta = c5.reference_model(tau, kM)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    S0 = 0.75 * x[s3.I_S]
    bp = bv.BehaviourParamsV2(decay_lambda=lam)
    last, win, S_at = {l: -1 for l in s3.LIFTS}, [], {}
    for day in range(84):
        train = day < 42 and day % 7 in (0, 2, 4)
        if train:
            last = {l: day for l in s3.LIFTS}
        win = (win + [2.0 if train else 0.0])[-7:]
        g = np.full(3, float(s3.dose_strength(sum(win), 6.0)))
        u = dict(EI=EI_b, CI=0.55 * EI_b, g=g, gM=0.0, delta=delta, **pe.decay_inputs(day, last, S0, s3.LIFTS, bp, x))
        x, _ = s3.step_day(m, x, u, day)
        S_at[day + 1] = x[s3.I_S][0]
    Sl = S_at[40]
    return dict(loss_3wk_pct=100 * (1 - S_at[61] / Sl), loss_next_3wk_pct=100 * (1 - S_at[82] / S_at[61]),
                growth_after_last_session_pct=100 * (S_at[46] / Sl - 1))


def e1_reps():
    """Reps at a fixed load before/after the Craven lower-body contrast (A only)."""
    rows = []
    for rel in (0.65, 0.75, 0.85):
        r8 = om.reps_mean_sd(rel, "squat")[0]
        r5 = om.reps_mean_sd(rel / (1 - 0.0342), "squat")[0]
        rows.append(dict(rel=rel, reps_normal=r8, reps_short=r5, pct=100 * (r5 / r8 - 1)))
    return rows


def main():
    res = dict(E8_persons=e8_persons(), cessation_new=cessation(pp.DECAY_LAMBDA_V2), cessation_legacy_lambda=cessation(pp.DECAY_LAMBDA),
               gardiner=dict(f100_4h=pp.f_caffeine_min(100, 4, "piecewise"), f100_4h_linear=pp.f_caffeine_min(100, 4, "linear"),
                             f100_8h=pp.f_caffeine_min(100, 8, "piecewise"), f200_4h=pp.f_caffeine_min(200, 4, "piecewise")),
               met60=dict(e59_02054=pp.session_energy_kj_age("02054", 3.5, 70, 50, 59), e60_02054=pp.session_energy_kj_age("02054", 3.5, 70, 50, 60),
                          e59_02052=pp.session_energy_kj_age("02052", 5.0, 70, 50, 59), e60_02052=pp.session_energy_kj_age("02052", 5.0, 70, 50, 60)),
               e1_reps=e1_reps(), caffeine=dict(ka=px.CAF_KA, C_star_3=px.C_STAR_3))
    res["E8_max_dev"] = max(r["max_abs_ratio_dev"] for r in res["E8_persons"])
    os.makedirs(os.path.join(ROOT, "results", "p5_003"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "p5_003", "c6.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
