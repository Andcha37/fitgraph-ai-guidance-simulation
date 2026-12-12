"""FG-P3-003b: replication of Latella et al. (2024) main growth models on their own data file, and the
time-coding check (docs/validation_p3_003b_prereg.md, criteria L1-L4).

Data: OSF 23qth openipf-2021-08-04-1b35659c.csv (public domain), local copy, never committed.
Filters and model follow their R script (Growth_Modelling_Powerlifting.R) exactly, except:
  * a seeded sample of 8000 lifters (compute), 80 % fit / 20 % held out;
  * statsmodels MixedLM by ML instead of lme4 REML + Nelder-Mead; age_t0 and body weight are centred
    (does not change fit or predictions);
  * time-offset variants ln((t + c)/c), t = time - 1 weeks; c = 1 reproduces their log(time).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = r"C:\Users\user\fitgraph-research-data\external\latella_osf_23qth\openipf-2021-08-04-1b35659c.csv"
OUT = os.path.join(ROOT, "results", "p3_003")
DVS = {"Total": "TotalKg", "Squat": "Best3SquatKg", "Bench": "Best3BenchKg", "Deadlift": "Best3DeadliftKg"}
C_GRID = [1.0, 4.0, 13.0, 26.0, 52.0, 104.0]


def load() -> tuple[pd.DataFrame, dict]:
    use = ["Name", "Sex", "Event", "Equipment", "Division", "Age", "BodyweightKg", "Best3SquatKg", "Best3BenchKg",
           "Best3DeadliftKg", "TotalKg", "Date"]
    d = pd.read_csv(CSV, usecols=use, low_memory=False)
    d = d[(d.Event == "SBD") & (d.Equipment == "Raw") & (d.Division == "Open")
          & (d.Best3SquatKg > 0) & (d.Best3BenchKg > 0) & (d.Best3DeadliftKg > 0)].copy()
    d["Date"] = pd.to_datetime(d.Date)
    d = d.sort_values(["Name", "Date"])
    first = d.groupby("Name").Date.transform("min")
    d["time"] = np.round((d.Date - first).dt.days / 7.0) + 1.0
    d["age_t0"] = d.groupby("Name").Age.transform("first")
    n = d.groupby("Name").size()
    d = d[d.Name.isin(n[n >= 3].index)]
    audit = dict(n_rows=int(len(d)), n_lifters=int(d.Name.nunique()),
                 by_sex=d.groupby("Sex").Name.nunique().to_dict(), max_time_week=float(d.time.max()))
    return d, audit


def sample(d, n, seed):
    rng = np.random.default_rng(seed)
    names = d.Name.unique()
    pick = rng.choice(names, size=min(n, len(names)), replace=False)
    test = set(rng.choice(pick, size=len(pick) // 5, replace=False))
    x = d[d.Name.isin(pick)].copy()
    x["male"] = (x.Sex == "M").astype(float)
    x["test"] = x.Name.isin(test)
    return x


def design(x, c, sc):
    t = x.time - 1.0
    out = x.assign(ltm=np.log((t + c) / c), A=x.age_t0 - sc["age"], W=x.BodyweightKg - sc["bw"])
    return out


FORMULA = "y ~ ltm * A * male * W"


def fit(train, dv, c, sc):
    z = design(train, c, sc).dropna(subset=[DVS[dv], "A", "W"]).assign(y=lambda v: v[DVS[dv]])
    md = smf.mixedlm(FORMULA, z, groups=z["Name"], re_formula="~ltm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return md.fit(reml=False, method=["lbfgs", "powell"])


def predict_fe(r, ltm, A, male, W):
    row = pd.DataFrame(dict(ltm=ltm, A=A, male=male, W=W))
    from patsy import dmatrix
    X = dmatrix(r.model.data.design_info.builder if False else FORMULA.split("~")[1], row, return_type="dataframe")
    X = X[r.model.exog_names]
    return X.to_numpy() @ r.fe_params.to_numpy()


def pct_gain(r, c, sc_ref, weeks):
    out = {}
    for sex, male in (("M", 1.0), ("F", 0.0)):
        A, W = sc_ref[sex]["A"], sc_ref[sex]["W"]
        ltms = np.log((np.array([0.0] + list(weeks)) + c) / c)
        p = predict_fe(r, ltms, np.full(len(ltms), A), np.full(len(ltms), male), np.full(len(ltms), W))
        out[sex] = {int(w): float(p[i + 1] / p[0] - 1) for i, w in enumerate(weeks)}
    return out


def holdout(r, test, dv, c, sc):
    z = design(test, c, sc).dropna(subset=[DVS[dv], "A", "W"]).assign(y=lambda v: v[DVS[dv]])
    S = np.asarray(r.cov_re)
    s2 = r.scale
    em, e0 = [], []
    for _, g in z.groupby("Name"):
        g = g.sort_values("time")
        if len(g) < 2:
            continue
        mu = predict_fe(r, g.ltm.to_numpy(), g.A.to_numpy(), g.male.to_numpy(), g.W.to_numpy())
        z1 = np.array([1.0, g.ltm.iloc[0]])
        u = S @ z1 * (g.y.iloc[0] - mu[0]) / (z1 @ S @ z1 + s2)
        pred = mu + np.column_stack([np.ones(len(g)), g.ltm]) @ u
        em.extend(g.y.iloc[1:] - pred[1:])
        e0.extend(g.y.iloc[1:] - g.y.iloc[0])
    return dict(rmse_model=float(np.sqrt(np.mean(np.square(em)))), rmse_no_growth=float(np.sqrt(np.mean(np.square(e0)))),
                n=len(em))


def main(n_lifters=8000, seed=20261207):
    t0 = time.time()
    d, audit = load()
    print("audit", audit, round(time.time() - t0), "s", flush=True)
    x = sample(d, n_lifters, seed)
    train, test = x[~x.test], x[x.test]
    sc = dict(age=float(train.groupby("Name").age_t0.first().mean()), bw=float(train.BodyweightKg.mean()))
    ref = {s: dict(A=float(train[train.Sex == s].groupby("Name").age_t0.first().mean() - sc["age"]),
                   W=float(train[train.Sex == s].BodyweightKg.mean() - sc["bw"]),
                   age=float(train[train.Sex == s].groupby("Name").age_t0.first().mean()),
                   bw=float(train[train.Sex == s].BodyweightKg.mean())) for s in ("M", "F")}
    res = dict(audit=audit, n_lifters_sampled=int(x.Name.nunique()), n_train_rows=int(len(train)), seed=seed,
               centring=sc, reference_persons=ref, c_grid=C_GRID, dv={})
    for dv in DVS:
        llf, gains, conv, ho = {}, {}, {}, {}
        for c in C_GRID:
            r = fit(train, dv, c, sc)
            llf[c] = float(r.llf)
            conv[c] = bool(r.converged)
            gains[c] = pct_gain(r, c, ref, (52, 104, 520))
            if c == 1.0:
                ho[1.0] = holdout(r, test, dv, c, sc)
                r1 = r
            print(dv, "c", c, "llf", round(r.llf, 1), "conv", r.converged, "gain52", {k: round(v[52] * 100, 2) for k, v in gains[c].items()},
                  round(time.time() - t0), "s", flush=True)
            if c == max(llf, key=llf.get):
                rbest = r
        cbest = max(llf, key=llf.get)
        if cbest != 1.0:
            ho[cbest] = holdout(rbest, test, dv, cbest, sc)
        res["dv"][dv] = dict(llf=llf, converged=conv, c_best=cbest, dlogL_best_minus_c1=llf[cbest] - llf[1.0],
                             c1_rejected=llf[cbest] - llf[1.0] > 1.92, gains=gains, holdout=ho,
                             c1_fixed=r1.fe_params.to_dict(), c1_cov_re=np.asarray(r1.cov_re).tolist())
        print(dv, "c*", cbest, "dlogL", round(llf[cbest] - llf[1.0], 1), "holdout", ho, flush=True)
        json.dump(res, open(os.path.join(OUT, "latella_replication.json"), "w"), indent=2, default=float)
    print("done", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*(int(a) for a in sys.argv[1:])))
