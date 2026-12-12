"""FG-P3-004 checks E1-E14 (docs/validation_p3_004_prereg.md). Output: results/p3_004/physiology.json (local).

Uses only artificial persons and literature numbers; no KNHANES data.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import system_v3 as s3
from coupled_system import CoupledModel, StrengthParams, simulate as sim_v2
from energy_baseline import initial_baseline, faucon_ecf, FAUCON_M6
from physiology_hall import KCAL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "p3_004")
OPL = os.path.join(ROOT, "results", "p3_003", "opl_mixed_model.json")

# Pelland 2026 OSF 6z3xu, 'Control Adjusted Marginal Effects for Weekly Volume' (fractional), point estimates in %.
PELLAND_STR = [0.00, 7.59, 10.25, 11.60, 12.42, 12.97, 13.36, 13.66, 13.89, 14.08, 14.23, 14.36, 14.46, 14.56, 14.64,
               14.71, 14.77, 14.82, 14.87, 14.92, 14.96, 14.99, 15.03, 15.06, 15.08, 15.11, 15.13, 15.16, 15.18, 15.20,
               15.21, 15.23, 15.25]                                     # V = 0..32
PELLAND_HYP = [0.00, 0.74, 1.30, 1.78, 2.21, 2.60, 2.95, 3.29, 3.60, 3.90, 4.18, 4.45, 4.72, 4.97, 5.21, 5.45, 5.68,
               5.90, 6.12, 6.33, 6.54, 6.74, 6.94, 7.14, 7.33, 7.52, 7.70, 7.88, 8.06, 8.24, 8.41, 8.58, 8.75, 8.92,
               9.08, 9.24, 9.40, 9.56, 9.72, 9.87, 10.03, 10.18, 10.33, 10.47, 10.62, 10.77]  # V = 0..45
PELLAND_FREQ_STR = [0.00, 12.72, 17.32, 19.68, 21.12, 22.09, 22.79]   # frequency 0..6 (strength; separate model)


def fit_shape(table, shape):
    V = np.arange(len(table), dtype=float)
    y = np.log1p(np.asarray(table) / 100.0)
    f = shape(V)
    A = float(f @ y / (f @ f))
    pred = 100 * np.expm1(A * f)
    return dict(A=A, max_abs_err_pp=float(np.max(np.abs(pred - table))), pred=pred.round(2).tolist())


def demo_person(sex_male=True, W=78.0, H=175.0, age=30.0, F0=15.0):
    b, info = initial_baseline(sex_male, W, H, age, F0=F0, pal_base=1.55, carb_share=0.55)
    return b, info


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    opl = json.load(open(OPL))["fits"]
    c_m = np.array([opl["M_bench"]["c_best_week"], opl["M_squat"]["c_best_week"], opl["M_deadlift"]["c_best_week"]])
    beta = np.array([opl["M_bench"]["fixed"]["ltm"], opl["M_squat"]["fixed"]["ltm"], opl["M_deadlift"]["fixed"]["ltm"]])
    S0 = np.array([80.0, 100.0, 130.0])
    sp = s3.StrengthLog(beta=beta, c=c_m)

    # E1 exact vs RHS (g = 1, d = 0) using the full model with constant intake
    b, _ = demo_person()
    m = s3.ModelV3(base=b, strength=sp, smm=None, r_M=0.45)
    x = m.x0(S0, 0.45 * b.L0)
    u = dict(EI=b.EI_b, CI=b.CI_b, g=np.ones(3), gM=0.0)
    for day in range(364):
        x, _ = s3.step_day(m, x, u, day, rtol=1e-11, atol=1e-12)
    exact = s3.exact_log_strength(S0, 0.0, 52.0, beta, c_m)
    res["E1"] = dict(max_rel_err=float(np.max(np.abs(x[s3.I_S] / exact - 1))), pass_=bool(np.max(np.abs(x[s3.I_S] / exact - 1)) <= 1e-8))
    # E2
    x0 = m.x0(S0, 0.45 * b.L0)
    res["E2"] = dict(pass_=bool(np.array_equal(x0[s3.I_S], S0)))
    # E3
    Sn, Tn = s3.strength_day_step_log(S0, np.array([3.0, 0, 10]), np.zeros(3), beta, c_m)
    res["E3"] = dict(pass_=bool(np.array_equal(Sn, S0) and np.array_equal(Tn, [3.0, 0, 10])))
    # E4 path independence: two g paths reaching the same T
    S_a, T_a = S0.copy(), np.zeros(3)
    S_b, T_b = S0.copy(), np.zeros(3)
    for k in range(70):
        S_a, T_a = s3.strength_day_step_log(S_a, T_a, np.ones(3), beta, c_m)
    for k in range(35):
        S_b, T_b = s3.strength_day_step_log(S_b, T_b, 2 * np.ones(3), beta, c_m)
    for k in range(35):
        S_b, T_b = s3.strength_day_step_log(S_b, T_b, np.zeros(3), beta, c_m)
    res["E4"] = dict(T=T_a.tolist(), max_abs_diff=float(np.max(np.abs(S_a - S_b))), pass_=bool(np.allclose(T_a, T_b) and np.max(np.abs(S_a - S_b)) <= 1e-12))
    # E5 linearised vs exact
    e5 = {}
    for wk in (13, 52, 520):
        ex = s3.exact_log_strength(S0, 0, wk, beta, c_m)
        li = s3.linearised_strength(S0, 0, wk, beta, c_m)
        e5[wk] = dict(exact_gain_pct=(100 * (ex / S0 - 1)).round(3).tolist(), linear_gain_pct=(100 * (li / S0 - 1)).round(3).tolist(),
                      rel_diff_pct=(100 * (li / ex - 1)).round(4).tolist())
    res["E5"] = e5
    # E6 scale guard
    try:
        s3.StrengthLog(beta=beta, c=c_m, scale="kg")
        ok = False
    except ValueError:
        ok = True
    try:
        s3.StrengthKg(b=[5, 5, 5], c=[1, 1, 1], scale="log")
        ok = False
    except ValueError:
        ok = ok and True
    res["E6"] = dict(pass_=ok)
    # E8 Pelland shapes
    fs = fit_shape(PELLAND_STR, s3.f_strength)
    fh = fit_shape(PELLAND_HYP, s3.f_hyp)
    ff = fit_shape(PELLAND_FREQ_STR, s3.f_strength)
    res["E8"] = dict(strength=dict(A=fs["A"], max_abs_err_pp=fs["max_abs_err_pp"], pass_=fs["max_abs_err_pp"] <= 0.10),
                     hypertrophy=dict(A=fh["A"], max_abs_err_pp=fh["max_abs_err_pp"], pass_=fh["max_abs_err_pp"] <= 0.10),
                     frequency_strength_report=dict(A=ff["A"], max_abs_err_pp=ff["max_abs_err_pp"],
                                                    note="separate Pelland model (volume entered linearly); not multiplied with the volume shape"),
                     pass_=bool(fs["max_abs_err_pp"] <= 0.10 and fh["max_abs_err_pp"] <= 0.10))
    # g(V) table for V_ref scenarios
    res["g_table"] = {str(vr): {str(v): round(float(s3.dose_strength(v, vr)), 4) for v in (0, 1, 2, 3, 6, 10, 20)} for vr in (3.0, 6.0, 12.0)}
    res["gM_table"] = {str(vr): {str(v): round(float(s3.dose_smm(v, vr)), 4) for v in (0, 2, 4, 10, 20, 40)} for vr in (6.0, 10.0, 20.0)}
    # E9
    res["E9"] = dict(pass_=bool(s3.dose_strength(0, 6) == 0 and abs(s3.dose_strength(6, 6) - 1) < 1e-15 and s3.dose_smm(0, 10) == 0
                                and abs(s3.dose_smm(10, 10) - 1) < 1e-15))
    # E10 SMM
    e10 = {}
    ok = True
    for tau, ref in ((8, 1.52), (26, 2.89), (52, 3.84)):
        k = s3.k_M_from_target(tau)
        at105 = float(s3.delta_M_H(10.5, tau, k))
        at52 = float(s3.delta_M_H(52, tau, k))
        at16 = float(s3.delta_M_H(16, tau, k))
        e10[tau] = dict(k_M_kg_per_day=k, at_10_5wk=at105, at_16wk=at16, at_52wk=at52, reported=ref)
        ok = ok and abs(at105 - 1.11) <= 1e-12 and abs(at52 - ref) <= 0.01
    res["E10"] = dict(by_tau=e10, pass_=bool(ok))
    # E11 + E12 full model with H, energy and mass
    smm = s3.SMMParams(tau_M=26)
    mH = s3.ModelV3(base=b, strength=sp, smm=smm, r_M=0.45)
    x = mH.x0(S0, 0.45 * b.L0)
    minR, maxres, maxW = 1e9, 0.0, 0.0
    uH = dict(EI=b.EI_b, CI=b.CI_b, g=np.ones(3), gM=1.0)
    for day in range(364):
        x, dg = s3.step_day(mH, x, uH, day)
        minR = min(minR, dg["R"])
        maxres = max(maxres, abs(dg["energy_residual"]))
        W = x[0] + x[1] + 3.7 * x[2] + x[3]
        maxW = max(maxW, abs(W - dg["BW"]))
    dM = x[s3.I_M] - 0.45 * b.L0
    res["E11"] = dict(min_R=minR, max_energy_residual=maxres, max_W_identity_err=maxW, dM_52wk=dM, dL_52wk=x[1] - b.L0, dF_52wk=x[0] - b.F0,
                      pass_=bool(minR >= 0 and maxres <= 1e-6 and maxW <= 1e-9))
    # E12: gM = 0 vs FG-P3-002 coupled model (minimal, H=0)
    m2 = CoupledModel(base=b, strength=StrengthParams(b=S0 * beta, c=c_m), r_M=0.45)
    u2 = lambda d: dict(EI=b.EI_b * 0.85, CI=b.CI_b * 0.85)
    s2 = sim_v2(m2, m2.x0(S0), u2, 120)
    x = mH.x0(S0, 0.45 * b.L0)
    for day in range(120):
        x, _ = s3.step_day(mH, x, dict(EI=b.EI_b * 0.85, CI=b.CI_b * 0.85, g=np.zeros(3), gM=0.0), day)
    res["E12"] = dict(max_abs_diff_hall=float(np.max(np.abs(x[:5] - s2["X"][-1, :5]))), M_vs_rM_L=float(abs(x[s3.I_M] - 0.45 * x[1])),
                      pass_=bool(np.max(np.abs(x[:5] - s2["X"][-1, :5])) <= 1e-8 and abs(x[s3.I_M] - 0.45 * x[1]) <= 1e-8))
    # E13 ECF error scales
    rng = np.random.default_rng(20261207)
    e13 = {}
    mu = float(faucon_ecf(True, 78, 175, 30))
    for scl in (0.5, 1.0, 2.0):
        draws = mu + rng.normal(0, scl * FAUCON_M6["bias_iqr_L"] / 1.349, 100000)
        e13[scl] = dict(mean=float(draws.mean()), sd=float(draws.std()), n_le0=int((draws <= 0).sum()))
    res["E13"] = dict(mu_ref_person=mu, by_scale=e13)
    # E14 external SMM comparisons (report only)
    res["E14"] = dict(abe2003=dict(weeks=16, mean_kg=4.2, per_subject=[4.1, 5.1, 3.5], sd=float(np.std([4.1, 5.1, 3.5], ddof=1)), method="whole-body MRI, n=3 untrained young men",
                                   model_16wk={t: e10[t]["at_16wk"] for t in e10}),
                      nelson1994_secondhand=dict(weeks=52, range_kg=[1.4, 1.6], method="urinary creatinine / neutron activation, postmenopausal women; cited in Abe 2003 discussion (primary not read)",
                                                 model_52wk={t: e10[t]["at_52wk"] for t in e10}))
    # E7 person mapping demo across a synthetic range (no population data)
    e7 = {}
    for mode in ("fixed", "raw_cond", "rank_cond"):
        rows = []
        for S0b, z in ((40, -1.5), (60, -0.5), (80, 0.0), (110, 1.0)):
            r = s3.opl_person_beta(opl["M_bench"], 1, "bench", 30, 78, S0b, mode, z, 0.0)
            rows.append(dict(S0=S0b, beta=round(r["beta"], 4), resid_z_opl=round(r["resid_z_opl"], 2)))
        e7[mode] = rows
    res["E7_demo"] = e7
    json.dump(res, open(os.path.join(OUT, "physiology.json"), "w"), indent=2, default=float)
    for k, v in res.items():
        if isinstance(v, dict) and "pass_" in v:
            print(k, "PASS" if v["pass_"] else "FAIL")
    print("E8", res["E8"]["strength"]["A"], res["E8"]["strength"]["max_abs_err_pp"], res["E8"]["hypertrophy"]["A"], res["E8"]["hypertrophy"]["max_abs_err_pp"], "freq", res["E8"]["frequency_strength_report"])
    print("E5", json.dumps(e5))
    print("E10", json.dumps(e10))
    print("E11", res["E11"])
    print("E14", json.dumps(res["E14"]))
    print("E7", json.dumps(e7))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
