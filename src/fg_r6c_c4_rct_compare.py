"""FG-RESET-001-R6-C C4-RCT: existing strength laws (R6-C = R2 OPL beta + c_S, C4-P, C4-O) vs the RCT candidates on the
same RCT arms (D1 Pelland + D2 Lyristakis). Each fixed law keeps its own beta and c (and g = G0); only the background
delta_D and the variance components are fitted. Also the 52-week trained gain grid of every law.
  py -3.13 src/fg_r6c_c4_rct_compare.py   -> calibration/fg_r6c_c4_rct_compare.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_estimate as r2  # noqa: E402
import fg_r6c_c4_rct as R  # noqa: E402
import fg_r6c_c4_rct_a1 as A  # noqa: E402

OUT = os.path.join(R.ROOT, "calibration", "fg_r6c_c4_rct_compare.json")
C_S_R2 = 1.114681065697473
LB = json.load(open(os.path.join(R.ROOT, "calibration", "fg_r6c_c4_lambda_b.json")))["results"]
OPL = json.load(open(r2.OPL))["fits"]


def beta_opl(male, lift, age, bw):
    return r2.opl_beta(OPL, male, lift, min(64.0, max(18.0, age)), bw)


def beta_tr(male, lift, age):
    f = LB[f"{'M' if male else 'F'}_{lift}"]["main"]
    return f["coef"]["ltm"] + f["coef"]["ltmZ"] * (min(64.0, max(18.0, age)) - 40.0) / 10.0, f["c_best"]


def law(name, female, upper, age, bw=76.5):
    lift = "bench" if upper else "squat"
    if name == "R6C":
        b = female * beta_opl(False, lift, age, bw) + (1 - female) * beta_opl(True, lift, age, bw)
        return b, C_S_R2
    bm, cm = beta_tr(True, lift, age)
    bf, cf = beta_tr(False, lift, age)
    b = female * bf + (1 - female) * bm
    if name == "C4P":
        return b, C_S_R2
    return b, female * cf + (1 - female) * cm          # C4O (delta0 omitted: it is in calendar units)


def fit_fixed(d, name):
    bc = [law(name, f, u, a if np.isfinite(a) else 40.0, w if np.isfinite(w) else 76.5) for f, u, a, w in zip(d["female"], d["upper"], d["age"], d["bw"])]
    b = np.array([x[0] for x in bc])
    c = np.array([x[1] for x in bc])
    m = R.Model(d, R.MODELS["M0"])
    pred = b * np.log1p(d["dose"].to_numpy(float) / c)

    def mean(th, dose=None, Xb=None, Xc=None, D2=None):
        return th[0] * (1 - m.D2) + th[1] * m.D2 + pred
    m.mean = mean
    m.names = ["delta_D1", "delta_D2", "x", "y", "ln_tau2", "ln_omega2"]
    th, nll = m.fit(fixed={2: 0.0, 3: 0.0})
    return dict(m2ll=2 * nll, k=4, aic=2 * nll + 8, delta_D1=float(th[0]), delta_D2=float(th[1]), beta_median=float(np.median(b)),
                beta_neg_arms=int((b <= 0).sum()), mean_resid_trained=float((m.y - mean(th))[d["control"].to_numpy() == 0].mean()))


def main():
    d, _ = R.combined()
    a1 = json.load(open(A.OUT))
    out = dict(note="fixed laws use g = G0 and their own beta, c; RCT rows are the fitted A1 candidates", laws={})
    for nm in ("R6C", "C4P", "C4O"):
        out["laws"][nm] = fit_fixed(d, nm)
    for k in ("G0|M0", "G1|M0", "G1|M1"):
        f = a1["fits"][k]
        out["laws"][f"RCT_{k}"] = dict(m2ll=f["m2ll"], k=f["k"], aic=f["aic"], loso_lpd=f["loso_lpd"], gates=f["gates"])
    # 52-week trained gain (no ageing / background), V = 6 sets/week over F = 2 sessions, moderate load
    th = a1["fits"]["G1|M0"]["theta"]
    b_r, c_r = math.exp(th["ln_b0"]), math.exp(th["ln_c0"])
    g0, g1 = 1.0 * 6 / 7, 1.0 * 2 * (3 / 4)            # G0: f_s(6); G1: F f_s(V/F) = 2 f_s(3)
    grid = {}
    for sx in ("M", "F"):
        for lift in ("bench", "squat"):
            for age in (20, 30, 45, 60):
                f, up = (1.0 if sx == "F" else 0.0), lift == "bench"
                row = {}
                for nm in ("R6C", "C4P", "C4O"):
                    b, c = law(nm, f, up, age)
                    row[nm] = math.exp(b * math.log1p(g0 * 52 / c)) - 1
                row["RCT_G1|M0"] = math.exp(b_r * math.log1p(g1 * 52 / c_r)) - 1
                grid[f"{sx}|{lift}|{age}"] = row
    out["grid52_V6"] = grid
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    for k, v in out["laws"].items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    for k, v in grid.items():
        print(k, {a: round(100 * b, 1) for a, b in v.items()})


if __name__ == "__main__":
    main()
