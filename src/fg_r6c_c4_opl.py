"""FG-RESET-001-R6-C stage 2, C4: can the OPL strength growth be split into a training term and a calendar (age) term?

Candidate (docs/fg_reset_001_r6c_c4_c6_review.md): dlog S/dt = beta_train * T'/(T + c) - lambda_age. For a lifter who keeps
training at the reference dose (T = t, OPL competitors), it integrates to
    ln S(t) - ln S(0) = beta_train ln(1 + t/c) - lambda t,
so the existing OPL model (one log term) is the special case lambda = 0. Both terms are estimated here WITHIN lifters
(lifter fixed effects: the person intercept is removed by demeaning), per sex, lift and age band at the first meet, with the
body weight at the meet as covariate (as in the OPL model), c = the existing profiled c_best_week, and cluster-robust SEs by
lifter. Data: the same OPL extract as FG-P3-003 (public domain; results/p3_003/opl_long.pkl). Aggregates only.
This is competition performance of people who keep competing (survivorship); the calendar term is net of everything linear
in time for continuing competitors (ageing, and any plateau), not a clean ageing effect. Stated, not hidden.

  py -3.13 src/fg_r6c_c4_opl.py      -> calibration/fg_r6c_c4_opl.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL = os.path.join(ROOT, "results", "p3_003", "opl_long.pkl")
FITS = os.path.join(ROOT, "results", "p3_003", "opl_mixed_model.json")
OUT = os.path.join(ROOT, "calibration", "fg_r6c_c4_opl.json")
LIFTS = {"bench": "Best3BenchKg", "squat": "Best3SquatKg", "deadlift": "Best3DeadliftKg"}
BANDS = ((18, 30, "18-29"), (30, 40, "30-39"), (40, 50, "40-49"), (50, 65, "50-64"))
C_SENS = (13.0, 26.0, 52.0, 104.0)


def _within(df, cols, y):
    g = df.groupby("Name")
    X = df[cols].to_numpy(float) - g[cols].transform("mean").to_numpy(float)
    Y = df[y].to_numpy(float) - g[y].transform("mean").to_numpy(float)
    return X, Y


def fe_ols(df, cols, y="y"):
    """Lifter fixed-effects OLS (within transformation) with lifter-clustered sandwich SEs (small-sample factor G/(G-1))."""
    X, Y = _within(df, cols, y)
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ Y)
    e = Y - X @ b
    names = df["Name"].to_numpy()
    order = np.argsort(names, kind="stable")
    Xs, es, ns = X[order], e[order], names[order]
    cut = np.flatnonzero(ns[1:] != ns[:-1]) + 1
    meat = np.zeros((len(cols), len(cols)))
    for Xi, ei in zip(np.split(Xs, cut), np.split(es, cut)):
        s = Xi.T @ ei
        meat += np.outer(s, s)
    G = len(cut) + 1
    inv = np.linalg.inv(XtX)
    V = inv @ meat @ inv * G / (G - 1)
    se = np.sqrt(np.diag(V))
    cond = float(np.linalg.cond(X / X.std(axis=0)))
    corr = float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]) if len(cols) > 1 else None
    return dict(coef=dict(zip(cols, b.tolist())), se=dict(zip(cols, se.tolist())), n_rows=len(df), n_lifters=G,
                cond_standardised=cond, corr_within_ltm_t=corr, resid_sd=float(e.std()))


def main():
    d = pd.read_pickle(PKL)
    fits = json.load(open(FITS))["fits"]
    out = dict(source="OpenPowerlifting extract of FG-P3-003 (raw, IPF, SBD, >= 3 meets, follow-up <= 10 y, age at first meet 18-64)",
               model="ln y_it = a_i + beta_train ln(1 + t/c) + delta t_years + g W_it (+ e); lifter fixed effects; cluster-robust SE",
               lambda_note="lambda_age = -delta (per year); positive lambda = decline", results={})
    for sex in ("M", "F"):
        for lift, col in LIFTS.items():
            key = f"{sex}_{lift}"
            c = float(fits[key]["c_best_week"])
            x = d[(d.Sex == sex) & (d[col] > 0)].copy()
            x["y"] = np.log(x[col].astype(float))
            x["t_years"] = x.t_wk / 52.1775
            x["W"] = x.BodyweightKg.astype(float)
            res = {}
            for lo, hi, lab in BANDS:
                xb = x[(x.age0 >= lo) & (x.age0 < hi)].copy()
                if xb.Name.nunique() < 30:
                    res[lab] = dict(n_lifters=int(xb.Name.nunique()), status="too few lifters")
                    continue
                xb["ltm"] = np.log((xb.t_wk + c) / c)
                one = fe_ols(xb, ["ltm", "W"])
                two = fe_ols(xb, ["ltm", "t_years", "W"])
                sens = {}
                for cc in C_SENS:
                    xb["ltm"] = np.log((xb.t_wk + cc) / cc)
                    r = fe_ols(xb, ["ltm", "t_years", "W"])
                    sens[str(cc)] = dict(beta_train=r["coef"]["ltm"], se_beta=r["se"]["ltm"], delta=r["coef"]["t_years"], se_delta=r["se"]["t_years"])
                res[lab] = dict(
                    n_lifters=two["n_lifters"], n_rows=two["n_rows"], age0_mean=float(xb.age0.mean()), followup_years_mean=float(xb.groupby("Name").t_years.max().mean()),
                    log_only=dict(beta=one["coef"]["ltm"], se=one["se"]["ltm"]),
                    log_plus_linear=dict(beta_train=two["coef"]["ltm"], se_beta=two["se"]["ltm"], delta_per_year=two["coef"]["t_years"],
                                         se_delta=two["se"]["t_years"], lambda_age_per_year=-two["coef"]["t_years"],
                                         corr_within_ltm_t=two["corr_within_ltm_t"], cond=two["cond_standardised"]),
                    c_sensitivity=sens)
            # profile c for the extended model (sum of band RSS; band-specific coefficients), as the OPL model profiled c
            prof = {}
            for cc in (4.0, 8.0, 13.0, 26.0, 39.0, 52.0, 78.0, 104.0, 156.0, 208.0):
                rss = 0.0
                for lo, hi, lab in BANDS:
                    xb = x[(x.age0 >= lo) & (x.age0 < hi)].copy()
                    xb["ltm"] = np.log((xb.t_wk + cc) / cc)
                    X, Y = _within(xb, ["ltm", "t_years", "W"], "y")
                    bb = np.linalg.lstsq(X, Y, rcond=None)[0]
                    rss += float(((Y - X @ bb) ** 2).sum())
                prof[str(cc)] = rss
            cb = min(prof, key=prof.get)
            at = {}
            for lo, hi, lab in BANDS:
                xb = x[(x.age0 >= lo) & (x.age0 < hi)].copy()
                xb["ltm"] = np.log((xb.t_wk + float(cb)) / float(cb))
                r = fe_ols(xb, ["ltm", "t_years", "W"])
                at[lab] = dict(beta_train=r["coef"]["ltm"], se_beta=r["se"]["ltm"], delta=r["coef"]["t_years"], se_delta=r["se"]["t_years"])
            out["results"][key] = dict(c_week=c, bands=res, extended_profile_rss_by_c=prof, extended_c_best=float(cb), at_extended_c_best=at)
            print(key, "extended c_best", cb, {b: (round(v["beta_train"], 4), round(v["delta"], 4)) for b, v in at.items()})
            print(key, {b: (round(v["log_only"]["beta"], 4), round(v["log_plus_linear"]["beta_train"], 4), round(v["log_plus_linear"]["delta_per_year"], 4))
                        for b, v in res.items() if "log_only" in v})
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
