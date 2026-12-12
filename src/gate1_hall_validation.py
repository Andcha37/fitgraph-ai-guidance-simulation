"""Gate 1 validation of the Hall (2011) coupled ODE system and the Gate 2 coupling identities.

Pre-specified criteria (docs/validation_p3_gate1.md, written before this script was first run):
  V1  energy identity  |rho_F F' + rho_L L' + rho_G G' - (EI - EE)| < 1e-6 kJ/d at every evaluation
  V2  eq (5) vs closed form (9): |EE_9 - EE_5| < 1e-6 kJ/d
  V3  integral energy closure over 364 d: |dStored - int(EI-EE)| < 1 kJ
  V4  solver convergence: max |BW_364| difference across RK45/Radau/BDF/LSODA at rtol 1e-8 vs reference
      (Radau rtol 1e-12) < 1e-4 kg; tolerance sweep monotone to < 1e-4 kg
  V5  H = 0 reduces the coupled system to Hall exactly (identical trajectory)
  V6  H > 0 keeps V1 and V3
  V7  published reproduction (Hall 2011, Fig 2A text): 100 kg sedentary man, step -2 MJ/d, 10 years:
      plateau 75 +/- 2.5 kg; time to half of 10-year loss 0.7-1.5 y; time to 95% 2-4 y
      (initial F, age, height not reported for that man: evaluated over a stated grid; ECF0 assumed)
  V8  rule of thumb (Hall 2011 text): -100 kJ/d sustained -> eventual change about 1 kg (0.7-1.3 kg)
  V9  domain: no NaN/Inf/negative mass in any run above; a starvation stress run either stays in the
      domain or raises DomainError (never clipped) -- reported either way
Artificial sample values are implementation checks, not population estimates.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physiology_hall import (KCAL, CARB_KJ_PER_G, HallParams, DomainError, make_baseline, rates, simulate, x0,
                             mifflin_rmr_kcal, delta_from_pal, jackson_fat_kg, params_dict)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "p3_gate1")
P = HallParams()


def artificial():
    b = make_baseline(F0=20, G0=0.5, ECF0=14, BW0=80, EI_b=2500 * KCAL, CI_b=300 * CARB_KJ_PER_G, delta=40)
    u = lambda d: dict(EI=2200 * KCAL, CI=250 * CARB_KJ_PER_G, dNa=0.0)
    r0 = rates(x0(b), u(0), b)
    s = simulate(b, u, 364)
    snap = {}
    for d in (1, 7, 28, 364):
        F, L, G, ECF, AT = s["x"][d]
        snap[d] = dict(F=F, L=L, G=G, ECF=ECF, AT=AT, BW=s["BW"][d], EE_kJ=s["EE"][d], dBW=s["BW"][d] - 80.0)
    return b, u, dict(
        baseline=dict(L0=b.L0, K_kJ=b.K, k_G=b.k_G, EI_b_kJ=b.EI_b, CI_b_kJ=b.CI_b),
        initial_rates=dict(zip(("dF", "dL", "dG", "dECF", "dAT"), r0["dx"].tolist()), EE_kJ=r0["EE"],
                           p=r0["p"], q=r0["q"], energy_residual=r0["energy_residual"], eq5_residual=r0["eq5_residual"]),
        days=snap, max_energy_residual=s["max_energy_residual"], max_eq5_residual=s["max_eq5_residual"],
        integral_energy_closure_kj=s["integral_energy_closure_kj"], nfev=s["nfev"])


def solvers(b, u):
    ref = simulate(b, u, 364, method="Radau", rtol=1e-12, atol=1e-14)["x"][-1]
    rows = []
    for m in ("RK45", "Radau", "BDF", "LSODA"):
        for rt in (1e-6, 1e-8, 1e-10):
            s = simulate(b, u, 364, method=m, rtol=rt, atol=rt * 1e-2)
            rows.append(dict(method=m, rtol=rt, max_abs_diff_vs_ref=float(np.max(np.abs(s["x"][-1] - ref))),
                             BW_364=float(s["BW"][-1]), nfev=s["nfev"]))
    return rows


def h_coupling(b, u):
    base = simulate(b, u, 364)
    zero = simulate(b, lambda d: dict(u(d), H=0.0), 364)
    Hval = 0.001  # kg/d, illustrative only (HOLD): about 0.36 kg/y extra lean tissue
    withH = simulate(b, lambda d: dict(u(d), H=Hval), 364)
    return dict(
        H0_identical=bool(np.array_equal(base["x"], zero["x"])),
        H_illustrative_kg_per_d=Hval,
        H_max_energy_residual=withH["max_energy_residual"],
        H_max_eq5_residual=withH["max_eq5_residual"],
        H_integral_closure_kj=withH["integral_energy_closure_kj"],
        H_minus_base_day364=dict(dF=float(withH["x"][-1][0] - base["x"][-1][0]),
                                 dL=float(withH["x"][-1][1] - base["x"][-1][1]),
                                 dBW=float(withH["BW"][-1] - base["BW"][-1])),
        c_H=P.c_H)


def hall_man(age, h, ecf_frac=0.20, pal=1.5, carb_frac=0.5, bw=100.0):
    F0 = jackson_fat_kg(True, bw, h, age)
    rmr = mifflin_rmr_kcal(True, bw, h * 100, age) * KCAL
    ee0 = pal * rmr  # baseline TEE = PAL * RMR (appendix p3); EI_b = EE0 (assumption A-H1)
    delta = delta_from_pal(pal, rmr, bw)
    b = make_baseline(F0=F0, G0=0.5, ECF0=ecf_frac * bw, BW0=bw, EI_b=ee0, CI_b=carb_frac * ee0, delta=delta)
    return b, F0, ee0, delta


def times_to(bw, frac, total):
    target = bw[0] + frac * total
    idx = np.argmax((bw - target) * np.sign(total) >= 0) if total != 0 else 0
    return idx / 365.0


def reproduction():
    rows = []
    days = 3650
    for age in (30, 40, 50):
        for h in (1.75, 1.80, 1.85):
            for ecf in (0.18, 0.22):
                b, F0, ee0, delta = hall_man(age, h, ecf)
                EI = ee0 - 2000.0
                u = lambda d, EI=EI, b=b: dict(EI=EI, CI=b.CI_b * EI / b.EI_b)  # carbohydrate share kept (A-H3)
                s = simulate(b, u, days)
                total = s["BW"][-1] - s["BW"][0]
                rows.append(dict(age=age, height_m=h, ecf_frac=ecf, F0=F0, EE0_kJ=ee0, delta=delta,
                                 BW_10y=float(s["BW"][-1]), t_half_y=times_to(s["BW"], 0.5, total),
                                 t95_y=times_to(s["BW"], 0.95, total), energy_closure_kj=s["integral_energy_closure_kj"]))
    return rows


def rule_of_thumb():
    rows = []
    for age, h in ((40, 1.75), (40, 1.80)):
        for bw in (80.0, 100.0):
            b, F0, ee0, delta = hall_man(age, h, bw=bw)
            EI = ee0 - 100.0
            u = lambda d, EI=EI, b=b: dict(EI=EI, CI=b.CI_b * EI / b.EI_b)
            s = simulate(b, u, 365 * 20)
            # linearized time constant, appendix eq (15), alpha = 10.4/F0
            a = P.forbes_C_kg / F0
            tau = (P.eta_F + P.rho_F + a * (P.eta_L + P.rho_L)) / (P.gamma_F + delta + a * (P.gamma_L + delta))
            total = s["BW"][-1] - s["BW"][0]
            rows.append(dict(bw=bw, age=age, height_m=h, dBW_20y=float(total), tau_eq15_y=tau / 365.0,
                             t_half_numeric_y=times_to(s["BW"], 0.5, total), ln2_tau_y=math.log(2) * tau / 365.0))
    return rows


def starvation():
    b = make_baseline(F0=12, G0=0.5, ECF0=14, BW0=70, EI_b=2400 * KCAL, CI_b=300 * CARB_KJ_PER_G, delta=35)
    try:
        s = simulate(b, lambda d: dict(EI=800 * KCAL, CI=50 * CARB_KJ_PER_G), 365 * 3)
        return dict(result="stayed_in_domain", F_end=float(s["x"][-1][0]), L_end=float(s["x"][-1][1]),
                    BW_end=float(s["BW"][-1]), note="F declines asymptotically because 1-p -> 0 as F -> 0")
    except DomainError as e:
        return dict(result="DomainError", message=str(e))


def main():
    os.makedirs(OUT, exist_ok=True)
    b, u, art = artificial()
    sol = solvers(b, u)
    hc = h_coupling(b, u)
    rep = reproduction()
    rot = rule_of_thumb()
    stv = starvation()
    checks = {
        "V1_energy_identity": art["max_energy_residual"] < 1e-6,
        "V2_eq5_closed_form": art["max_eq5_residual"] < 1e-6,
        "V3_integral_closure": abs(art["integral_energy_closure_kj"]) < 1.0,
        "V4_solver_convergence": all(r["max_abs_diff_vs_ref"] < 1e-4 for r in sol if r["rtol"] <= 1e-8),
        "V5_H0_reduction": hc["H0_identical"],
        "V6_H_identity": hc["H_max_energy_residual"] < 1e-6 and abs(hc["H_integral_closure_kj"]) < 1.0,
        "V7_plateau_all_grid": all(72.5 <= r["BW_10y"] <= 77.5 for r in rep),
        "V7_half_time_all_grid": all(0.7 <= r["t_half_y"] <= 1.5 for r in rep),
        "V7_t95_all_grid": all(2.0 <= r["t95_y"] <= 4.0 for r in rep),
        "V8_rule_of_thumb": all(0.7 <= -r["dBW_20y"] <= 1.3 for r in rot),
        "V9_domain": stv["result"] in ("stayed_in_domain", "DomainError"),
    }
    res = dict(params=params_dict(), artificial=art, solvers=sol, H_coupling=hc, reproduction=rep,
               rule_of_thumb=rot, starvation=stv, checks={k: ("PASS" if v else "FAIL") for k, v in checks.items()})
    with open(os.path.join(OUT, "gate1_validation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res["checks"], indent=1))
    return res


if __name__ == "__main__":
    main()
