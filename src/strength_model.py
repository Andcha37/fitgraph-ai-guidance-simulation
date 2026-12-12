"""FitGraph research — FG-P2-003 Task B: initial latent e1RM for the barbell bench press,
back squat and deadlift.

Inputs are public data only (no KNHANES raw data):
  * GymStreak b5_strength_standards.csv (CC BY 4.0). Estimated 1RM by Epley from the best
    1–10-rep set in the last 12 months; app users; percentiles p25/p50/p75/p90 by sex,
    sex x age, and sex x 10 kg bodyweight band (no joint age x bodyweight).
  * OpenPowerlifting bulk CSV (public domain). Measured competition 1RM, used only for
    the dependence between lifts (athletes).

Model (an explicit ASSUMPTION where the data can't identify it):
  log e1RM_l = a_{l,s} + b_{l,s} * log(BW) + age_adj_{l,s}(age) + sigma_{l,s} * e_l
  * a, b    weighted least squares of each sex x bodyweight-band lognormal mu on log(band
            mid-point), weighted by n_users
  * age_adj sex x age-band mu minus the sex-level mu (ASSUMED additive and independent of
            bodyweight). Ages beyond GymStreak's coverage take the nearest band's value and
            are flagged age_extrapolated
  * sigma   n_users-weighted mean of the bodyweight-band lognormal sigmas (dispersion given BW)
  * e       standard normal, correlated across lifts with R = OpenPowerlifting within-sex
            residual correlation (after log BW, age, age^2), scaled by lambda (sensitivity)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

SM_VERSION = "0.1.0"
LIFTS = {"bench": "Barbell_Bench_Press", "squat": "Barbell_Squats", "deadlift": "Barbell_Deadlift"}
OPL_COLS = {"bench": "Best3BenchKg", "squat": "Best3SquatKg", "deadlift": "Best3DeadliftKg"}
PCT = {"p25_kg": 0.25, "p50_kg": 0.50, "p75_kg": 0.75, "p90_kg": 0.90}
Z = {k: NormalDist().inv_cdf(p) for k, p in PCT.items()}
SEXMAP = {"male": 1, "female": 2}


# --------------------------------------------------------------- GymStreak fits
def fit_lognormal_quantiles(row: pd.Series) -> dict:
    """Least squares of log(q_p) = mu + sigma * z_p over the published percentiles."""
    ks = [k for k in PCT if pd.notna(row.get(k))]
    z = np.array([Z[k] for k in ks])
    y = np.log(np.array([float(row[k]) for k in ks]))
    A = np.column_stack([np.ones_like(z), z])
    (mu, sigma), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = np.exp(mu + sigma * z)
    obs = np.exp(y)
    rel = np.abs(pred - obs) / obs
    return {"mu": float(mu), "sigma": float(sigma), "max_rel_err": float(rel.max()),
            "rel_err": dict(zip(ks, rel.round(4).tolist()))}


def band_mid(band: str) -> tuple[float, float, float]:
    s = band.replace(" kg", "")
    lo, hi = [float(x) for x in s.split("-")]
    return lo, hi, (lo + hi + 1) / 2.0  # 10 kg bands like 70-79 -> mid 75


def fit_gymstreak(csv_path: Path) -> dict:
    d = pd.read_csv(csv_path)
    out: dict = {"source": "GymStreak b5_strength_standards.csv (CC BY 4.0)", "cells": [], "lifts": {}}
    for _, r in d.iterrows():
        if r["ex"] not in LIFTS.values():
            continue
        f = fit_lognormal_quantiles(r)
        out["cells"].append({"ex": r["ex"], "split": r["split"], "sex": r["sex"],
                             "band": "" if pd.isna(r["band"]) else r["band"], "n_users": int(r["n_users"]),
                             "quantiles_kg": {k: float(r[k]) for k in PCT}, **f})
    cells = pd.DataFrame(out["cells"])
    for lift, ex in LIFTS.items():
        for sx, s in SEXMAP.items():
            c = cells[(cells.ex == ex) & (cells.sex == sx)]
            sexrow = c[c.split == "sex"].iloc[0]
            bw = c[c.split == "sex_x_bodyweight"].copy()
            mids = bw["band"].map(lambda b: band_mid(b)[2])
            w = bw["n_users"].to_numpy(float)
            X = np.column_stack([np.ones(len(bw)), np.log(mids.to_numpy(float))])
            Wx = X.T * w
            a, b = np.linalg.solve(Wx @ X, Wx @ bw["mu"].to_numpy(float))
            resid = bw["mu"].to_numpy(float) - X @ np.array([a, b])
            sigma = float(np.average(bw["sigma"], weights=w))
            age = c[c.split == "sex_x_age"].copy()
            age_adj = {r.band: float(r.mu - sexrow.mu) for r in age.itertuples()}
            bw_range = (min(band_mid(x)[0] for x in bw["band"]), max(band_mid(x)[1] for x in bw["band"]))
            out["lifts"].setdefault(lift, {})[str(s)] = {
                "a": float(a), "b": float(b), "sigma": sigma, "sigma_marginal_sex": float(sexrow.sigma),
                "bw_fit_resid_sd": float(np.sqrt(np.average(resid ** 2, weights=w))),
                "age_adj": age_adj, "age_bands_covered": sorted(age_adj), "bw_range_kg": bw_range,
                "sex_median_kg": float(sexrow["quantiles_kg"]["p50_kg"]), "n_users_sex": int(sexrow.n_users)}
    return out


# ------------------------------------------------------- OpenPowerlifting dependence
def opl_dependence(zip_path: Path, equipment: str = "Raw", min_age: int = 18, max_age: int = 64) -> dict:
    z = zipfile.ZipFile(zip_path)
    name = [i for i in z.namelist() if i.endswith(".csv")][0]
    use = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg", "Best3SquatKg", "Best3BenchKg",
           "Best3DeadliftKg", "Date", "Federation", "Tested"]
    parts = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=use, chunksize=500_000, low_memory=False):
            ch = ch[(ch.Event == "SBD") & (ch.Equipment == equipment) & ch.Sex.isin(["M", "F"])]
            ch = ch[ch.Age.between(min_age, max_age)]
            for c in OPL_COLS.values():
                ch = ch[ch[c] > 0]          # negative values are failed attempts
            ch = ch[ch.BodyweightKg > 0]
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    n_entries = len(d)
    d = d.sort_values("Date").drop_duplicates("Name", keep="first")   # first eligible meet per lifter
    out = {"source": f"OpenPowerlifting {name} (public domain)", "filter":
           f"Event=SBD, Equipment={equipment}, age {min_age}-{max_age}, all three lifts > 0, first meet per lifter",
           "n_entries_before_dedup": int(n_entries), "by_sex": {}}
    for sx, s in (("M", 1), ("F", 2)):
        x = d[d.Sex == sx]
        L = np.log(x[[OPL_COLS[k] for k in LIFTS]].to_numpy(float))
        X = np.column_stack([np.ones(len(x)), np.log(x.BodyweightKg), x.Age, x.Age ** 2])
        beta, *_ = np.linalg.lstsq(X, L, rcond=None)
        R = np.corrcoef((L - X @ beta).T)
        raw = np.corrcoef(L.T)
        out["by_sex"][str(s)] = {"n_lifters": int(len(x)), "resid_corr": R.round(4).tolist(),
                                 "raw_log_corr": raw.round(4).tolist(), "order": list(LIFTS),
                                 "eigenvalues": np.linalg.eigvalsh(R).round(4).tolist(),
                                 "median_kg": {k: float(np.median(x[OPL_COLS[k]])) for k in LIFTS},
                                 "median_bw": float(np.median(x.BodyweightKg)), "median_age": float(np.median(x.Age))}
    return out


# ------------------------------------------------------------- generation
def age_adjust(p: dict, age: float) -> tuple[float, bool]:
    bands = sorted(p["age_adj"], key=lambda b: int(b.split("-")[0]))
    for b in bands:
        lo, hi = map(int, b.split("-"))
        if lo <= age <= hi:
            return p["age_adj"][b], False
    lo0 = int(bands[0].split("-")[0])
    near = bands[0] if age < lo0 else bands[-1]
    return p["age_adj"][near], True


def add_strength(pop: pd.DataFrame, sp: dict, seed: int, lam: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Adds latent e1RM (kg) per lift to a generated population (needs sex, age, HE_wt)."""
    rng = np.random.default_rng(seed)
    lifts = list(LIFTS)
    bounds = {"bench": (0.1, 2.5), "squat": (0.15, 3.5), "deadlift": (0.15, 4.0)}
    out = pop.copy()
    rej, extrap = 0, 0
    vals = {l: np.empty(len(pop)) for l in lifts}
    flag = np.zeros(len(pop), bool)
    for s in (1, 2):
        R = np.array(sp["dependence"]["by_sex"][str(s)]["resid_corr"])
        R = lam * R + (1 - lam) * np.eye(3)
        Lc = np.linalg.cholesky(R)
        idx = np.where(pop.sex.to_numpy() == s)[0]
        for i in idx:
            bw, age = float(pop.HE_wt.iat[i]), float(pop.age.iat[i])
            mus, sig, ex = [], [], False
            for l in lifts:
                p = sp["marginals"]["lifts"][l][str(s)]
                adj, e = age_adjust(p, age)
                ex = ex or e
                mus.append(p["a"] + p["b"] * math.log(bw) + adj)
                sig.append(p["sigma"])
            while True:
                e = Lc @ rng.standard_normal(3)
                v = np.exp(np.array(mus) + np.array(sig) * e)
                if all(bounds[l][0] <= v[j] / bw <= bounds[l][1] for j, l in enumerate(lifts)):
                    break
                rej += 1
            for j, l in enumerate(lifts):
                vals[l][i] = v[j]
            flag[i] = ex
            extrap += int(ex)
    for l in lifts:
        out[f"e1RM_{l}"] = np.round(vals[l], 1)
    out["strength_age_extrapolated"] = flag
    meta = {"lambda": lam, "rejections": rej, "age_extrapolated": extrap,
            "note": ("Latent e1RM under GymStreak app-user marginals (Epley, 1–10 reps) with an assumed additive "
                     "age effect and athlete-derived dependence between lifts. Performing a lift and being measured "
                     "on it are NOT modelled here. Not validated for Korean adults.")}
    return out, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gymstreak", type=Path, required=True)
    ap.add_argument("--opl-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sp = {"version": SM_VERSION, "marginals": fit_gymstreak(a.gymstreak), "dependence": opl_dependence(a.opl_zip)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(sp, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote strength parameters to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
