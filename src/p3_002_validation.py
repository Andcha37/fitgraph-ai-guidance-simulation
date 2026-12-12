"""Runs the pre-registered FG-P3-002 checks C1-C9 (docs/validation_p3_002_prereg.md).

Artificial sample only (no KNHANES). Writes results/p3_002/validation.json (local) and prints a summary.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physiology_hall import KCAL, CARB_KJ_PER_G, HallParams, make_baseline, simulate as hall_simulate, rates
from coupled_system import (CoupledModel, StrengthParams, rhs, simulate, strength_day_step, hall_equilibrium,
                            forbes_invariant_residual, DAYS_PER_WEEK)
from energy_baseline import faucon_ecf, initial_baseline
from validity_guard import check_trajectory

P = HallParams()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "p3_002")


def sample():
    return make_baseline(F0=20, G0=0.5, ECF0=14, BW0=80, EI_b=2500 * KCAL, CI_b=300 * CARB_KJ_PER_G, delta=40)


def SP():
    return StrengthParams(b=[8.0, 12.0, 14.0], c=[1.0, 1.0, 1.0])  # artificial values for structure checks only


def c1():
    b = sample()
    sched = {
        "deficit": lambda d: dict(EI=2000 * KCAL, CI=220 * CARB_KJ_PER_G),
        "surplus": lambda d: dict(EI=3000 * KCAL, CI=380 * CARB_KJ_PER_G),
        "alternating": lambda d: dict(EI=(2100 if d % 2 else 2900) * KCAL, CI=(240 if d % 2 else 360) * CARB_KJ_PER_G),
    }
    out = {}
    for k, f in sched.items():
        s = hall_simulate(b, f, 3650, rtol=1e-10, atol=1e-12)
        out[k] = float(np.max(np.abs(forbes_invariant_residual(s["x"], b))))
    return dict(max_abs_residual_kg=out, passed=all(v < 1e-6 for v in out.values()))


def c2():
    b = sample()
    EI, CI = 2200 * KCAL, 260 * CARB_KJ_PER_G
    eq = hall_equilibrium(b, EI, CI)
    s = hall_simulate(b, lambda d: dict(EI=EI, CI=CI), 365 * 30, rtol=1e-10, atol=1e-12)
    x = s["x"][-1]
    W = s["BW"]
    dist = np.abs(W - eq["W"])
    after3 = dist[365 * 3:]
    mono = bool(np.all(np.diff(after3) <= 1e-12))
    rel = lambda a, e: abs(a - e) / abs(e)
    res = dict(W_eq=eq["W"], W_30y=float(W[-1]), abs_diff_W=float(dist[-1]), F_eq=eq["F"], F_30y=float(x[0]),
               G_rel=rel(x[2], eq["G"]), ECF_rel=rel(x[3], eq["ECF"]), AT_rel=rel(x[4], eq["AT"]),
               monotone_after_year3=mono,
               years_to_within_0p5kg=float(np.argmax(dist < 0.5) / 365.0))
    res["passed"] = res["abs_diff_W"] < 0.05 and max(res["G_rel"], res["ECF_rel"], res["AT_rel"]) < 1e-6 and mono
    return res


def train_inputs(EI=2500 * KCAL, CI=300 * CARB_KJ_PER_G):
    def u(day):
        wd = day % 7
        g = np.array([1.0 if wd in (0, 3) else 0.0, 1.0 if wd in (1, 4) else 0.0, 1.0 if wd == 2 else 0.0]) * 3.5
        return dict(EI=EI, CI=CI, g=g, d=np.zeros(3))
    return u


def c3():
    b = sample()
    m = CoupledModel(base=b, strength=SP(), extended=False, r_M=0.6)
    u = train_inputs()
    S0 = np.array([80.0, 100.0, 120.0])
    s = simulate(m, m.x0(S0), u, 364)
    S, T = S0.copy(), np.zeros(3)
    maxS = maxT = 0.0
    for d in range(364):
        uu = u(d)
        S, T = strength_day_step(S, T, uu["g"], uu["d"], m.strength)
        maxS = max(maxS, float(np.max(np.abs(s["X"][d + 1, m.iS] - S))))
        maxT = max(maxT, float(np.max(np.abs(s["X"][d + 1, m.iT] - T))))
    # no training, H = 0 -> Hall block identical to physiology_hall.simulate
    u0 = lambda d: dict(EI=2200 * KCAL, CI=250 * CARB_KJ_PER_G)
    s0 = simulate(m, m.x0(S0), u0, 120, rtol=1e-10, atol=1e-12)
    h0 = hall_simulate(b, u0, 120, rtol=1e-10, atol=1e-12)
    hall_diff = float(np.max(np.abs(s0["X"][:, :5] - h0["x"])))
    return dict(max_S_diff_kg=maxS, max_T_diff_week=maxT, hall_block_max_diff=hall_diff,
                passed=maxS < 1e-6 and maxT < 1e-9 and hall_diff < 1e-8)


def c4():
    b = sample()
    m = CoupledModel(base=b, strength=SP(), r_M=0.6)
    u = lambda d: dict(EI=b.EI_b, CI=b.CI_b, g=np.ones(3))
    s = simulate(m, m.x0([80, 100, 120]), u, 7)
    T1 = s["X"][1, m.iT]
    T7 = s["X"][7, m.iT]
    return dict(T_after_1_day=T1.tolist(), T_after_7_days=T7.tolist(),
                passed=bool(np.allclose(T1, 1 / 7, atol=1e-12) and np.allclose(T7, 1.0, atol=1e-10)))


def c5_c6():
    b = sample()
    rM = 0.6
    m = CoupledModel(base=b, strength=SP(), extended=True, r_M=rM)
    x0 = m.x0([80, 100, 120])
    worst_mass = worst_ratio = worst_e = 0.0
    for H in (0.0, 0.004):
        u = lambda d, H=H: dict(EI=2600 * KCAL, CI=320 * CARB_KJ_PER_G, H=H, g=np.ones(3) * 2.0)
        s = simulate(m, x0, u, 182)
        X = s["X"]
        L, M = X[:, 1], X[:, 5]
        R = L - M
        worst_mass = max(worst_mass, float(np.max(np.abs((M + R) - L))))
        if H == 0.0:
            worst_ratio = float(np.max(np.abs(M / L - rM)))
        else:
            # at many states, energy identity of the RHS
            for x in X[::7]:
                _, r = rhs(0.0, x, u(0), m, full=True)
                worst_e = max(worst_e, abs(r["energy_residual"]))
            M_gain_H = float(M[-1] - M[0])
    return dict(c5=dict(max_mass_balance=worst_mass, max_ratio_dev_H0=worst_ratio,
                        passed=worst_mass < 1e-9 and worst_ratio < 1e-9),
                c6=dict(max_energy_residual=worst_e, passed=worst_e < 1e-8, M_gain_182d_H0p004=M_gain_H))


def c7():
    b = sample()
    s1 = hall_simulate(b, lambda d: dict(EI=800 * KCAL, CI=100 * CARB_KJ_PER_G), 3 * 365)
    X_before = s1["x"].copy()
    g = check_trajectory(s1["x"][:, 0], s1["BW"], s1["x"][:, 3], True, 1.75)
    same = bool(np.array_equal(X_before, s1["x"]))
    return dict(guard=dict(valid=g["valid"], first_exit_day=g["first_exit_day"], cause=g["cause"],
                           all={k: v["day"] for k, v in g["all"].items()}),
                states_identical=same, passed=same)


def c8():
    pts = [(True, 80, 175, 30), (True, 60, 165, 55), (False, 55, 160, 25), (False, 90, 170, 60)]
    worst = 0.0
    for sm, w, h, a in pts:
        hand = (-2.6631 if sm else -3.3407) + 0.1393 * w + 0.0455 * h + 0.0125 * a
        worst = max(worst, abs(float(faucon_ecf(sm, w, h, a)) - hand))
    return dict(max_abs_diff_L=worst, example_male_80kg_175cm_30y=float(faucon_ecf(True, 80, 175, 30)), passed=worst < 1e-12)


def c9():
    b, info = initial_baseline(True, 80.0, 178.0, 30.0, F0=16.0, pal_base=1.55, carb_share=0.55)
    m = CoupledModel(base=b, strength=SP(), r_M=0.6)
    x0 = m.x0([80, 100, 120])
    u0 = dict(EI=b.EI_b, CI=b.CI_b)
    dx, r0 = rhs(0.0, x0, u0, m, full=True)
    E_ex = 1200.0
    _, r1 = rhs(0.0, x0, dict(u0, E_ex=E_ex), m, full=True)
    dEE = r1["EE"] - r0["EE"]
    expect = E_ex / (1.0 + r0["q"])
    res = dict(EE0=r0["EE"], PALxRMR=1.55 * info["rmr_kj"], max_abs_dx0=float(np.max(np.abs(dx[:5]))),
               dEE=dEE, expected=expect)
    res["passed"] = abs(r0["EE"] - 1.55 * info["rmr_kj"]) < 1e-8 and res["max_abs_dx0"] < 1e-12 and abs(dEE - expect) < 1e-8
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    res = dict(C1=c1(), C2=c2(), C3=c3(), C4=c4(), **{k.upper(): v for k, v in c5_c6().items()}, C7=c7(),
               C8=c8(), C9=c9())
    with open(os.path.join(OUT, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    for k, v in res.items():
        print(k, "PASS" if v["passed"] else "FAIL", {kk: vv for kk, vv in v.items() if kk != "passed"})
    return 0 if all(v["passed"] for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
