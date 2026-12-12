"""FG-P3-003 strength growth: re-estimation of a Latella et al. (2024)-type mixed-effects growth model on
OpenPowerlifting (public domain, local copy rev 8f6b8c6a, 2026-11-28).

Latella et al. 2024 (Sports Med 54:753-774, doi:10.1007/s40279-023-01962-6) used OpenIPF 2021-08-04 and
mixed-effects growth models; the full text and the OSF script were not readable in this task, so their
filters, time coding and coefficients are NOT reproduced. This is a re-estimation with our own, stated choices:

  Data   Event=SBD, Equipment=Raw, ParentFederation=IPF, Sex M/F, all three lifts > 0, BW > 0, Age known,
         Place not DQ/DD/NS/G; one entry per lifter-day (max total); sex-conflicting names dropped;
         lifters with >= 3 meets; follow-up <= 10 years; age at first meet 18-64.
  Model  per sex and lift (Sex interaction handled by stratification):
           ln y_it = b0 + b1 ltm + b2 A + b3 W_it + b4 ltm A + b5 ltm W_it + b6 A W_it + b7 ltm A W_it
                     + u0_i + u1_i ltm + e_it,   (u0, u1) ~ N(0, Sigma)
         ltm = ln((t + c)/c), t = weeks since first meet, c = time offset (week), profiled by ML over a grid.
         A = age at first meet, W = body weight at the meet, each centred and divided by 2 SD (Gelman 2008).
  Mapping to the coupled system (g = 1 at the reference dose, i.e. a competing lifter's usual training):
         dS/dt = b (dT/dt)/(T + c); with ln-scale slope beta_i, b_i ~= S_i beta_i (local linearisation, stated).

This is competition performance growth among people who keep competing (survivorship), not a causal response to
a training dose. It is used for the shape (log time) and the intercept-slope covariance, not as a dose effect.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPL = r"C:\Users\user\fitgraph-research-data\external\openpowerlifting\openpowerlifting-latest.zip"
OUT = os.path.join(ROOT, "results", "p3_003")
LIFT_COLS = {"bench": "Best3BenchKg", "squat": "Best3SquatKg", "deadlift": "Best3DeadliftKg"}
C_GRID = [1.0, 4.0, 13.0, 26.0, 52.0, 104.0, 208.0]


def extract(cache=os.path.join(OUT, "opl_long.pkl")) -> tuple[pd.DataFrame, dict]:
    if os.path.exists(cache):
        d = pd.read_pickle(cache)
        return d, json.load(open(cache + ".audit.json"))
    z = zipfile.ZipFile(OPL)
    name = [i for i in z.namelist() if i.endswith(".csv")][0]
    use = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg", *LIFT_COLS.values(), "TotalKg", "Place",
           "ParentFederation", "Date"]
    parts = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=use, chunksize=500_000, low_memory=False):
            ch = ch[(ch.Event == "SBD") & (ch.Equipment == "Raw") & (ch.ParentFederation == "IPF")
                    & ch.Sex.isin(["M", "F"]) & ch.Age.notna() & (ch.BodyweightKg > 0)
                    & ~ch.Place.astype(str).isin(["DQ", "DD", "NS", "G"])]
            for c in LIFT_COLS.values():
                ch = ch[ch[c] > 0]
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    audit = dict(source=name, n_entries_filtered=int(len(d)))
    conflict = d.groupby("Name").Sex.nunique()
    d = d[~d.Name.isin(conflict[conflict > 1].index)]
    d = d.sort_values("TotalKg").drop_duplicates(["Name", "Date"], keep="last")
    d["Date"] = pd.to_datetime(d.Date)
    d = d.sort_values(["Name", "Date"])
    first = d.groupby("Name").Date.transform("min")
    d["t_wk"] = (d.Date - first).dt.days / 7.0
    d["age0"] = d.groupby("Name").Age.transform("first")
    d = d[(d.t_wk <= 520) & d.age0.between(18, 64)]
    nm = d.groupby("Name").size()
    d = d[d.Name.isin(nm[nm >= 3].index)]
    audit.update(n_entries_used=int(len(d)), n_lifters=int(d.Name.nunique()),
                 n_lifters_by_sex=d.groupby("Sex").Name.nunique().to_dict())
    os.makedirs(OUT, exist_ok=True)
    d.to_pickle(cache)
    json.dump(audit, open(cache + ".audit.json", "w"))
    return d, audit


def prep(d: pd.DataFrame, sex: str, lift: str, n_lifters: int, seed: int):
    x = d[d.Sex == sex]
    rng = np.random.default_rng(seed)
    names = x.Name.unique()
    pick = rng.choice(names, size=min(n_lifters, len(names)), replace=False)
    x = x[x.Name.isin(pick)].copy()
    x["y"] = np.log(x[LIFT_COLS[lift]].astype(float))
    sc = dict(age_mean=float(x.groupby("Name").age0.first().mean()), age_2sd=float(2 * x.groupby("Name").age0.first().std()),
              bw_mean=float(x.BodyweightKg.mean()), bw_2sd=float(2 * x.BodyweightKg.std()))
    x["A"] = (x.age0 - sc["age_mean"]) / sc["age_2sd"]
    x["W"] = (x.BodyweightKg - sc["bw_mean"]) / sc["bw_2sd"]
    test = set(rng.choice(pick, size=len(pick) // 5, replace=False))
    x["test"] = x.Name.isin(test)
    return x, sc


def fit(x: pd.DataFrame, c: float):
    x = x.assign(ltm=np.log((x.t_wk + c) / c))
    md = smf.mixedlm("y ~ ltm * A * W", x, groups=x["Name"], re_formula="~ltm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = md.fit(reml=False, method=["lbfgs", "powell"])
    return r


def holdout_rmse(r, test: pd.DataFrame, c: float) -> dict:
    """Predict later meets from the first meet only (empirical-Bayes intercept/slope given y_1)."""
    t = test.assign(ltm=np.log((test.t_wk + c) / c))
    fe = r.fe_params
    S = np.asarray(r.cov_re)               # [[s00, s01], [s01, s11]] (ln scale)
    s2 = r.scale
    Xb = r.model.exog_names
    errs_m, errs_0 = [], []
    for _, g in t.groupby("Name"):
        g = g.sort_values("t_wk")
        Xg = pd.DataFrame({"Intercept": 1.0, "ltm": g.ltm, "A": g.A, "W": g.W, "ltm:A": g.ltm * g.A, "ltm:W": g.ltm * g.W,
                           "A:W": g.A * g.W, "ltm:A:W": g.ltm * g.A * g.W})[Xb].to_numpy()
        mu = Xg @ fe.to_numpy()
        z1 = np.array([1.0, g.ltm.iloc[0]])
        v1 = z1 @ S @ z1 + s2
        u = S @ z1 * (g.y.iloc[0] - mu[0]) / v1     # E[u | y_1]
        Z = np.column_stack([np.ones(len(g)), g.ltm])
        pred = mu + Z @ u
        errs_m.extend(np.exp(g.y.iloc[1:]) - np.exp(pred[1:]))
        errs_0.extend(np.exp(g.y.iloc[1:]) - np.exp(g.y.iloc[0]))
    rm = float(np.sqrt(np.mean(np.square(errs_m))))
    r0 = float(np.sqrt(np.mean(np.square(errs_0))))
    return dict(rmse_model_kg=rm, rmse_no_growth_kg=r0, n_pred=len(errs_m), passed=rm < r0)


def main(n_lifters=6000, seed=20261207):
    t0 = time.time()
    d, audit = extract()
    print("extract", audit, round(time.time() - t0), "s", flush=True)
    res = dict(audit=audit, c_grid_week=C_GRID, n_lifters_sampled=n_lifters, seed=seed, fits={})
    for sex in ("M", "F"):
        for lift in LIFT_COLS:
            x, sc = prep(d, sex, lift, n_lifters, seed)
            train, test = x[~x.test], x[x.test]
            prof = {}
            fits = {}
            for c in C_GRID:
                r = fit(train, c)
                prof[c] = float(r.llf)
                fits[c] = r
                print(sex, lift, "c", c, "llf", round(r.llf, 2), "conv", r.converged, round(time.time() - t0), "s", flush=True)
            cbest = max(prof, key=prof.get)
            r = fits[cbest]
            S = np.asarray(r.cov_re)
            fe = r.fe_params
            b1 = float(fe["ltm"])
            gain = {w: float(np.exp(b1 * np.log((w + cbest) / cbest)) - 1) for w in (13, 26, 52, 104, 520)}
            key = f"{sex}_{lift}"
            res["fits"][key] = dict(
                scaling=sc, n_train_lifters=int(train.Name.nunique()), n_train_rows=int(len(train)),
                profile_llf_by_c=prof, c_best_week=cbest,
                delta_llf_vs_best={c: prof[cbest] - v for c, v in prof.items()},
                fixed=fe.to_dict(), fixed_se=r.bse_fe.to_dict(),
                cov_re=S.tolist(), corr_u0_u1=float(S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])), resid_var=float(r.scale),
                converged=bool(r.converged),
                mean_gain_ref_person=gain,
                holdout=holdout_rmse(r, test, cbest))
            print(key, json.dumps(res["fits"][key]["holdout"]), "c*", cbest, "gain52", round(gain[52], 4), flush=True)
            json.dump(res, open(os.path.join(OUT, "opl_mixed_model.json"), "w"), indent=2, default=float)
    print("done", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*(int(a) for a in sys.argv[1:])))
