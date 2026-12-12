"""FG-RESET-001-R6-C C4: continuous ageing rate lambda(a) from OPL (docs/fg_reset_001_r6c_c4_lambda_prereg.md).

  ln y_it = a_i + (b0 + b1 Z_i) ln(1 + t/c) + d0 t - k1 Q1_it - k2 Q2_it + g W_it + e_it
  lambda(a) = k1 (a - K)_+ + k2 (a - K)_+^2   (per year, log units; Q1, Q2 exact integrals over the current age)
Lifter fixed effects (within transformation), lifter-clustered SEs, c profiled. Aggregates only. No engine change.

  py -3.13 src/fg_r6c_c4_lambda.py   -> calibration/fg_r6c_c4_lambda.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_r6c_c4_opl import LIFTS, PKL, _within, fe_ols  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "fg_r6c_c4_lambda.json")
BANDJ = os.path.join(ROOT, "calibration", "fg_r6c_c4_opl.json")
C_GRID = (4.0, 8.0, 13.0, 26.0, 39.0, 52.0, 78.0, 104.0, 156.0, 208.0)
AGES = (30, 35, 40, 45, 50, 55, 60, 64)
SE_AGES = (35, 45, 55, 64)
WK = 52.1775
# Hughes et al. 2001 abstract: % per decade -> log units per year
HUGHES_R = {("M", "bench"): 0.12, ("F", "bench"): 0.02, ("M", "squat"): 0.14, ("F", "squat"): 0.14, ("M", "deadlift"): 0.14, ("F", "deadlift"): 0.14}


def design(x, c, knot, quad=True):
    t = x.t_wk / WK
    a0 = x.age0.astype(float)
    at = a0 + t
    p0, p1 = np.maximum(a0 - knot, 0.0), np.maximum(at - knot, 0.0)
    ltm = np.log1p(x.t_wk / c)
    Z = (a0 - 40.0) / 10.0
    d = pd.DataFrame({"Name": x.Name.values, "y": x.y.values, "ltm": ltm.values, "ltmZ": (ltm * Z).values, "t": t.values,
                      "nQ1": -((p1 ** 2 - p0 ** 2) / 2.0).values, "W": x.W.values})
    cols = ["ltm", "ltmZ", "t", "nQ1", "W"]
    if quad:
        d["nQ2"] = -((p1 ** 3 - p0 ** 3) / 3.0).values
        cols.insert(4, "nQ2")
    return d, cols


def rss(d, cols):
    X, Y = _within(d, cols, "y")
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    return float(((Y - X @ b) ** 2).sum()), len(Y)


def lam_table(fit, knot, quad):
    b, V = fit["coef"], fit["V"]
    names = fit["cols"]
    out = {}
    for a in AGES:
        u = max(a - knot, 0.0)
        gvec = np.zeros(len(names))
        gvec[names.index("nQ1")] = u
        if quad:
            gvec[names.index("nQ2")] = u * u
        lam = float(gvec @ np.array([b[n] for n in names]))
        se = float(math.sqrt(gvec @ V @ gvec))
        out[str(a)] = dict(lam=lam, se=se) if a in SE_AGES else dict(lam=lam)
    return out


def fit_at(x, c, knot, quad=True):
    d, cols = design(x, c, knot, quad)
    r = fe_ols(d, cols)
    # covariance for the delta method (re-derive from SEs is not enough): recompute sandwich
    X, Y = _within(d, cols, "y")
    XtX = X.T @ X
    bb = np.linalg.solve(XtX, X.T @ Y)
    e = Y - X @ bb
    names = d["Name"].to_numpy()
    order = np.argsort(names, kind="stable")
    Xs, es, ns = X[order], e[order], names[order]
    cut = np.flatnonzero(ns[1:] != ns[:-1]) + 1
    meat = np.zeros((len(cols), len(cols)))
    for Xi, ei in zip(np.split(Xs, cut), np.split(es, cut)):
        s = Xi.T @ ei
        meat += np.outer(s, s)
    G = len(cut) + 1
    inv = np.linalg.inv(XtX)
    r["V"] = inv @ meat @ inv * G / (G - 1)
    r["cols"] = cols
    return r


def closed_form(fit, c_wk, age, lam_fn, years=1.0):
    """52-week ln change at the reference dose: trained (T = t) and no stimulus."""
    b = fit["coef"]
    Z = (age - 40.0) / 10.0
    tw = years * WK
    lam_int = lam_fn(age, years)
    trained = (b["ltm"] + b["ltmZ"] * Z) * math.log1p(tw / c_wk) + b["t"] * years - lam_int
    return dict(trained_pct=100 * (math.exp(trained) - 1), untrained_pct=100 * (math.exp(-lam_int) - 1))


def main():
    d = pd.read_pickle(PKL)
    bands = json.load(open(BANDJ))["results"]
    out = dict(model="ln y = a_i + (b0 + b1 Z) ln(1+t/c) + d0 t - k1 Q1 - k2 Q2 + g W; lambda(a) = k1 (a-K)+ + k2 (a-K)+^2",
               prereg="docs/fg_reset_001_r6c_c4_lambda_prereg.md", results={})
    for sex in ("M", "F"):
        for lift, col in LIFTS.items():
            key = f"{sex}_{lift}"
            x = d[(d.Sex == sex) & (d[col] > 0)].copy()
            x["y"] = np.log(x[col].astype(float))
            x["W"] = x.BodyweightKg.astype(float)
            prof = {}
            for c in C_GRID:
                dd, cols = design(x, c, 30.0)
                prof[str(c)], n = rss(dd, cols)
            rmin = min(prof.values())
            cbest = float(min(prof, key=prof.get))
            cset = [float(k) for k, v in prof.items() if n * math.log(v / rmin) <= 3.84]
            main_fit = fit_at(x, cbest, 30.0)
            res = dict(n_lifters=main_fit["n_lifters"], n_rows=main_fit["n_rows"], c_profile_rss=prof, c_best=cbest, c_interval_set=cset,
                       coef=main_fit["coef"], se=main_fit["se"], lambda_main=lam_table(main_fit, 30.0, True))
            sens = {}
            for c in sorted(set(cset) | {13.0, 104.0}):
                if c == cbest:
                    continue
                sens[f"c={c}"] = lam_table(fit_at(x, c, 30.0), 30.0, True)
            for k in (25.0, 35.0):
                sens[f"knot={k}"] = lam_table(fit_at(x, cbest, k), k, True)
            lin = fit_at(x, cbest, 30.0, quad=False)
            sens["linear_k2=0"] = lam_table(lin, 30.0, False)
            res["sensitivity"] = sens
            # band comparison: mean lambda(a) over each band's current ages vs the age-differenced band value
            k1, k2 = main_fit["coef"]["nQ1"], main_fit["coef"]["nQ2"]
            lamf = lambda a: k1 * max(a - 30, 0) + k2 * max(a - 30, 0) ** 2  # noqa: E731
            at = bands[key]["at_extended_c_best"]
            y0 = at["18-29"]["delta"]
            res["band_check"] = {b: dict(band_value=y0 - at[b]["delta"], continuous_mean=float(np.mean([lamf(a + 0.5) for a in range(lo, hi)])))
                                 for b, lo, hi in (("30-39", 30, 40), ("40-49", 40, 50), ("50-64", 50, 65))}
            # external (Hughes) scaling: same shape, mean over 46-64 = lambda_H
            lamH = -math.log(1 - HUGHES_R[(sex, lift)]) / 10.0
            m = float(np.mean([lamf(a + 0.5) for a in range(46, 65)]))
            s = lamH / m if m != 0 else None
            res["external"] = dict(lambda_H=lamH, scale=s, mean_main_46_64=m,
                                   lambda_ext={str(a): (s * lamf(a) if s is not None else None) for a in AGES})
            integ = lambda f: (lambda age, yrs: float(np.mean([f(age + yrs * (i + 0.5) / 200) for i in range(200)])) * yrs)  # noqa: E731
            res["impact_52wk"] = {str(a): dict(main=closed_form(main_fit, cbest, a, integ(lamf)),
                                               external=(closed_form(main_fit, cbest, a, integ(lambda u: s * lamf(u))) if s is not None else None))
                                  for a in (30, 45, 60)}
            out["results"][key] = res
            print(key, "c", cbest, cset, {a: round(100 * v["lam"], 2) for a, v in res["lambda_main"].items()},
                  "ext x", None if s is None else round(s, 2), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
