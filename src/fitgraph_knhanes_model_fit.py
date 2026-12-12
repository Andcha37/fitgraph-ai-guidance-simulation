"""FitGraph research — FG-P2-002 Task A/B: fit the parameters of a conditional
population model from KNHANES 제9기 raw files. The output is aggregate-only.

The researcher runs this locally. Like fitgraph_knhanes_audit.py, it reads raw
files only from --data-dir (outside the repo) and writes only aggregate
parameters: proportions, means, covariances, regression coefficients, residual
SDs and weighted residual quantiles. Every cell or fit needs at least
`min_cell_unweighted` respondents. No rows, IDs, min/max values or resampled
records are written.

Model structure (an estimation order, not a causal claim):
  P(S, A)                    sex x 5-year age band, weighted proportions (pooled 2022–2024)
  P(H, logW | S, A10)        bivariate normal per sex x 10-year band (pooled 2022–2024);
                             a 2022–2023-only fit is also written for held-out validation on 2024
  P(PBF | S, A, H, W)        weighted least squares per sex; primary = 2022 (wt_bia);
                             sensitivity = 2022–2023 pooled, and 2024 (40–64, provisional weight)
                             FM = W * PBF / 100 and FFM = W - FM keep the identity W = FM + FFM
  P(ALM | S, A, H, FFM)      WLS per sex (appendicular lean; not whole-body SMM)
  P(D | S, A10)              BE5_1 categories 2..6 per sex x 10-year band (code 6 = "5+ days")
  P(SLP | S, A10)            weekly mean self-reported sleep, 2022–2023 pooled
  P(logEN, logPROT | S, A, W) WLS per sex (single-day 24-h recall; NOT usual intake)
Diagnostics: BE5_1 nonresponse comparison, the gap between BIA weight and exam
weight, PSD checks, and whether residuals look normal.

Usage:
  python src/fitgraph_knhanes_model_fit.py --data-dir C:/Users/user/fitgraph-research-data/knhanes \
      --out results/knhanes_model_params.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitgraph_knhanes_audit as au  # noqa: E402

FIT_VERSION = "0.2.0"  # + KNHANES grip strength aggregates (FG-P2-003 Task A)
SUP = au.SUPPRESSED
AGE5 = [(18, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59), (60, 64)]
AGE10 = [(18, 29), (30, 39), (40, 49), (50, 64)]
QS = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]

COLS = ["ID", "year", "kstrata", "psu", "sex", "age", "BE5_1", "wt_itvex", "wt_tot", "wt_bia",
        "HE_ht", "HE_wt", "BIA_ex", "BIA_FFM", "BIA_BFM", "BIA_PBF",
        "BIA_LRA", "BIA_LLA", "BIA_LRL", "BIA_LLL", "BP16_1", "BP16_2", "N_EN", "N_PROT",
        "GS_mea_r_1", "GS_mea_r_2", "GS_mea_l_1", "GS_mea_l_2"]
# Guide §3-7 (p.192) and §4-8 (p.14): grip measured 2022 age 10+, 2023 age 65+, 2024 age 40+;
# since 2019 the statistic is the max of the measured hand(s); two trials per hand from 2022.
GRIP_AGE = {"2022": (10, 200), "2023": (65, 200), "2024": (40, 200)}


# ---------------------------------------------------------------- data prep
def prep_year(df: pd.DataFrame, year: str) -> pd.DataFrame:
    df = au.normalize_columns(df, COLS)
    out = pd.DataFrame(index=df.index)
    for c in COLS:
        out[c] = df[c] if c in df else np.nan
    num = [c for c in COLS if c not in ("ID", "psu")]
    for c in num:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["psu"] = out["psu"].astype(str)
    out["year"] = int(year)
    for c in ("BP16_1", "BP16_2"):
        out[c] = out[c].mask(out[c].isin([88, 99]))
    out["BE5_1"] = out["BE5_1"]
    out["SLP_WEEK"] = (5 * out["BP16_1"] + 2 * out["BP16_2"]) / 7
    out["ALM"] = out[["BIA_LRA", "BIA_LLA", "BIA_LRL", "BIA_LLL"]].sum(axis=1, min_count=4)
    out["BMI"] = out["HE_wt"] / (out["HE_ht"] / 100) ** 2
    out["logW"] = np.log(out["HE_wt"])
    out["logEN"] = np.log(out["N_EN"].where(out["N_EN"] > 0))
    out["logPROT"] = np.log(out["N_PROT"].where(out["N_PROT"] > 0))
    out["in_age_sex"] = out["age"].between(18, 64) & out["sex"].isin([1, 2])
    out["pop"] = out["in_age_sex"] & out["BE5_1"].isin([2, 3, 4, 5, 6])
    out["bia_ok"] = out["BIA_ex"] == 1
    g = out[["GS_mea_r_1", "GS_mea_r_2", "GS_mea_l_1", "GS_mea_l_2"]]
    g = g.where((g > 0) & (g < 150))                 # guard against non-measurement codes
    out["GRIP"] = g.max(axis=1, skipna=True)         # max over both hands and both trials
    lo, hi = GRIP_AGE.get(year, (0, 200))
    out["grip_cov"] = out["age"].between(lo, hi)
    return out


def pool(frames: dict[str, pd.DataFrame], years: list[str], weights: list[str]) -> pd.DataFrame:
    """Guide §2-1: multiply each year's weight by its share of PSUs."""
    cnt = {y: frames[y]["psu"].nunique() for y in years}
    tot = sum(cnt.values())
    parts = []
    for y in years:
        f = frames[y].copy()
        for w in weights:
            f[w] = f[w] * cnt[y] / tot
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def band_of(age: pd.Series, bands) -> pd.Series:
    lab = pd.Series(pd.NA, index=age.index, dtype="object")
    for lo, hi in bands:
        lab[age.between(lo, hi)] = f"{lo}-{hi}"
    return lab


# ---------------------------------------------------------------- estimators
def wquant(y, w, qs=QS):
    return dict(zip([f"q{int(q * 100):02d}" for q in qs], au.weighted_quantiles(np.asarray(y, float), np.asarray(w, float), qs)))


def wskew(y, w):
    y, w = np.asarray(y, float), np.asarray(w, float)
    m = np.sum(w * y) / w.sum()
    v = np.sum(w * (y - m) ** 2) / w.sum()
    return float(np.sum(w * (y - m) ** 3) / w.sum() / v ** 1.5)


def mvn_fit(df: pd.DataFrame, cols: list[str], w: str, mask: pd.Series, min_cell: int) -> dict:
    m = mask & df[cols].notna().all(axis=1) & df[w].gt(0)
    n = int(m.sum())
    if n < min_cell:
        return {"n_unweighted": n if n >= min_cell else SUP, "status": SUP}
    X = df.loc[m, cols].to_numpy(float)
    wv = df.loc[m, w].to_numpy(float)
    mu = np.sum(X * wv[:, None], axis=0) / wv.sum()
    Xc = X - mu
    cov = (Xc * wv[:, None]).T @ Xc / wv.sum()
    eig = np.linalg.eigvalsh(cov)
    L = np.linalg.cholesky(cov) if eig.min() > 0 else None
    z = np.linalg.solve(L, Xc.T).T if L is not None else None
    return {"n_unweighted": n, "vars": cols, "mean": mu.tolist(), "cov": cov.tolist(),
            "eigenvalues": eig.tolist(), "psd": bool(eig.min() > 0),
            "weight_sum": float(wv.sum()),
            "std_resid_skew": [wskew(z[:, j], wv) for j in range(len(cols))] if z is not None else None,
            "std_resid_quantiles": [wquant(z[:, j], wv) for j in range(len(cols))] if z is not None else None}


def wls_fit(df: pd.DataFrame, y: str, xs: list[str], w: str, mask: pd.Series, min_cell: int) -> dict:
    m = mask & df[[y] + xs].notna().all(axis=1) & df[w].gt(0)
    n = int(m.sum())
    if n < max(min_cell, 10 * (len(xs) + 1)):
        return {"n_unweighted": n if n >= min_cell else SUP, "status": SUP}
    X = np.column_stack([np.ones(n)] + [df.loc[m, x].to_numpy(float) for x in xs])
    yy = df.loc[m, y].to_numpy(float)
    wv = df.loc[m, w].to_numpy(float)
    XtW = X.T * wv
    beta = np.linalg.solve(XtW @ X, XtW @ yy)
    r = yy - X @ beta
    rsd = float(np.sqrt(np.sum(wv * r ** 2) / wv.sum()))
    ybar = np.sum(wv * yy) / wv.sum()
    r2 = 1 - np.sum(wv * r ** 2) / np.sum(wv * (yy - ybar) ** 2)
    xmean = (X[:, 1:] * wv[:, None]).sum(0) / wv.sum() if xs else []
    xsd = np.sqrt(((X[:, 1:] - xmean) ** 2 * wv[:, None]).sum(0) / wv.sum()) if xs else []
    return {"n_unweighted": n, "y": y, "x": xs, "coef": dict(zip(["const"] + xs, beta.tolist())),
            "resid_sd": rsd, "r2": float(r2), "resid_skew": wskew(r, wv),
            "resid_quantiles_std": wquant(r / rsd, wv),
            "x_mean": dict(zip(xs, np.asarray(xmean).tolist())), "x_sd": dict(zip(xs, np.asarray(xsd).tolist()))}


def props(df: pd.DataFrame, key: pd.Series, w: str, mask: pd.Series, levels: list, min_cell: int) -> dict:
    m = mask & df[w].gt(0) & key.notna()
    tot = df.loc[m, w].sum()
    out = {"n_unweighted": int(m.sum()), "p": {}, "n": {}}
    for lv in levels:
        mm = m & (key == lv)
        k = int(mm.sum())
        out["n"][str(lv)] = k if k >= min_cell else SUP
        out["p"][str(lv)] = float(df.loc[mm, w].sum() / tot) if k >= min_cell else SUP
    return out


def prop_se(df: pd.DataFrame, ind: pd.Series, w: str, mask: pd.Series) -> float | None:
    se, _ = au.taylor_se_domain_mean(ind.astype(float), df[w], mask & df[w].gt(0),
                                     df["kstrata"], df["psu"])
    return se


# ---------------------------------------------------------------- main fit
def fit(frames: dict[str, pd.DataFrame], min_cell: int = 30) -> dict:
    P3 = pool(frames, ["2022", "2023", "2024"], ["wt_itvex", "wt_tot"])
    P2 = pool(frames, ["2022", "2023"], ["wt_itvex", "wt_tot"])
    for P in (P3, P2):
        P["a5"] = band_of(P["age"], AGE5)
        P["a10"] = band_of(P["age"], AGE10)
    pop3, pop2 = P3["pop"], P2["pop"]
    res: dict = {"min_cell_unweighted": min_cell}

    # 1. P(S, A5): pooled 2022–2024, wt_itvex
    key = P3["sex"].astype("Int64").astype(str) + "|" + P3["a5"].astype(str)
    levels = [f"{s}|{lo}-{hi}" for s in (1, 2) for lo, hi in AGE5]
    sa = props(P3, key, "wt_itvex", pop3, levels, min_cell)
    sa["se"] = {lv: prop_se(P3, key == lv, "wt_itvex", pop3) for lv in levels}
    sa["note"] = "Weighted population shares (pooled 2022–2024, wt_itvex). Age within a 5-year band: generator assumes uniform (assumption)."
    res["sex_age5"] = sa
    res["male_share"] = {"p": float(P3.loc[pop3 & (P3.sex == 1), "wt_itvex"].sum() / P3.loc[pop3, "wt_itvex"].sum()),
                         "se": prop_se(P3, P3.sex == 1, "wt_itvex", pop3)}

    # 2. (H, logW) | S, A10 (pooled 3y; and 2022–2023 only for held-out check on 2024)
    res["hw"] = {"pooled_2022_2024": {}, "fit_2022_2023": {}}
    for tag, P, pm in (("pooled_2022_2024", P3, pop3), ("fit_2022_2023", P2, pop2)):
        for s in (1, 2):
            for lo, hi in AGE10:
                cell = pm & (P.sex == s) & (P.a10 == f"{lo}-{hi}")
                res["hw"][tag][f"{s}|{lo}-{hi}"] = mvn_fit(P, ["HE_ht", "logW"], "wt_itvex", cell, min_cell)

    # 3. PBF | S, age, H, W (WLS per sex)
    F22 = frames["2022"]
    xs = ["age", "HE_ht", "HE_wt"]
    res["pbf"] = {"primary_2022_wt_bia": {}, "sens_2022_2023": {}, "check_2024_40_64": {}}
    P2b = P2.copy()
    P2b["w_bia_pool"] = np.where(P2b.year == 2022, P2b["wt_bia"], P2b["wt_itvex"])  # 2023 weight provisional
    for s in (1, 2):
        m22 = F22["pop"] & F22["bia_ok"] & (F22.sex == s)
        res["pbf"]["primary_2022_wt_bia"][str(s)] = wls_fit(F22, "BIA_PBF", xs, "wt_bia", m22, min_cell)
        res["pbf"]["sens_2022_2023"][str(s)] = wls_fit(P2b, "BIA_PBF", xs, "w_bia_pool", P2b["pop"] & P2b["bia_ok"] & (P2b.sex == s), min_cell)
        F24 = frames["2024"]
        res["pbf"]["check_2024_40_64"][str(s)] = wls_fit(F24, "BIA_PBF", xs, "wt_itvex",
                                                          F24["pop"] & F24["bia_ok"] & (F24.sex == s) & F24.age.between(40, 64), min_cell)
    res["pbf"]["note"] = ("2022 uses wt_bia (confirmed in the guide). 2023 and 2024 use wt_itvex, which is PROVISIONAL "
                          "until KDCA confirms it. FM = W*PBF/100 and FFM = W - FM use the exam weight HE_wt.")

    # 3b. BIA vs exam weight consistency: HE_wt - (FFM + BFM)
    gap = {}
    for y, F in frames.items():
        m = F["pop"] & F["bia_ok"] & F[["HE_wt", "BIA_FFM", "BIA_BFM"]].notna().all(axis=1)
        w = "wt_bia" if y == "2022" else "wt_itvex"
        m = m & F[w].gt(0)
        n = int(m.sum())
        if n >= min_cell:
            d = (F.loc[m, "HE_wt"] - (F.loc[m, "BIA_FFM"] + F.loc[m, "BIA_BFM"])).to_numpy(float)
            gap[y] = {"n_unweighted": n, "mean": float(np.average(d, weights=F.loc[m, w])),
                      "sd": float(au.weighted_sd(d, F.loc[m, w].to_numpy(float))),
                      "quantiles": wquant(d, F.loc[m, w].to_numpy(float), [0.05, 0.25, 0.5, 0.75, 0.95])}
    res["bia_weight_gap"] = gap

    # 4. ALM | S, age, H, FFM (2022 primary)
    res["alm"] = {}
    for s in (1, 2):
        m22 = F22["pop"] & F22["bia_ok"] & (F22.sex == s)
        res["alm"][str(s)] = wls_fit(F22, "ALM", ["age", "HE_ht", "BIA_FFM"], "wt_bia", m22, min_cell)

    # 5. D | S, A10 (pooled 3y) and association with body (mean BMI / PBF by D)
    res["be5"] = {}
    for s in (1, 2):
        for lo, hi in AGE10:
            cell = pop3 & (P3.sex == s) & (P3.a10 == f"{lo}-{hi}")
            res["be5"][f"{s}|{lo}-{hi}"] = props(P3, P3["BE5_1"], "wt_itvex", cell, [2, 3, 4, 5, 6], min_cell)
    assoc = {}
    for s in (1, 2):
        for d in (2, 3, 4, 5, 6):
            m = pop3 & (P3.sex == s) & (P3.BE5_1 == d) & P3.BMI.notna()
            n = int(m.sum())
            assoc[f"{s}|{d}"] = {"n_unweighted": n if n >= min_cell else SUP,
                                 "mean_bmi": float(np.average(P3.loc[m, "BMI"], weights=P3.loc[m, "wt_itvex"])) if n >= min_cell else SUP,
                                 "mean_age": float(np.average(P3.loc[m, "age"], weights=P3.loc[m, "wt_itvex"])) if n >= min_cell else SUP}
            m2 = F22["pop"] & F22["bia_ok"] & (F22.sex == s) & (F22.BE5_1 == d)
            n2 = int(m2.sum())
            assoc[f"{s}|{d}"]["mean_pbf_2022"] = float(np.average(F22.loc[m2, "BIA_PBF"], weights=F22.loc[m2, "wt_bia"])) if n2 >= min_cell else SUP
    res["be5_body_assoc"] = assoc

    # 6. BE5_1 nonresponse diagnostics (18–64, valid sex): groups by response
    nr = {}
    grp = {"no_rt(1)": P3.BE5_1 == 1, "rt(2-6)": P3.BE5_1.isin([2, 3, 4, 5, 6]),
           "nonresp(9)": P3.BE5_1 == 9, "missing": P3.BE5_1.isna()}
    for g, gm in grp.items():
        m = P3["in_age_sex"] & gm & P3.wt_itvex.gt(0)
        n = int(m.sum())
        if n < min_cell:
            nr[g] = {"n_unweighted": SUP}
            continue
        w = P3.loc[m, "wt_itvex"]
        bm = m & P3.BMI.notna()
        nr[g] = {"n_unweighted": n, "male_share": float(w[P3.loc[m, "sex"] == 1].sum() / w.sum()),
                 "mean_age": float(np.average(P3.loc[m, "age"], weights=w)),
                 "mean_bmi": float(np.average(P3.loc[bm, "BMI"], weights=P3.loc[bm, "wt_itvex"])) if bm.sum() >= min_cell else SUP,
                 "share_wt_missing_exam": float(P3.loc[m & P3.HE_wt.isna(), "wt_itvex"].sum() / w.sum())}
    res["be5_nonresponse"] = nr

    # 7. Sleep (2022–2023 self-reported weekly mean)
    res["sleep"] = {}
    for s in (1, 2):
        for lo, hi in AGE10:
            cell = pop2 & (P2.sex == s) & (P2.a10 == f"{lo}-{hi}") & P2.SLP_WEEK.notna()
            n = int(cell.sum())
            if n < min_cell:
                res["sleep"][f"{s}|{lo}-{hi}"] = {"n_unweighted": SUP}
                continue
            yv, wv = P2.loc[cell, "SLP_WEEK"].to_numpy(float), P2.loc[cell, "wt_itvex"].to_numpy(float)
            res["sleep"][f"{s}|{lo}-{hi}"] = {"n_unweighted": n, "mean": au.weighted_mean(yv, wv),
                                             "sd": au.weighted_sd(yv, wv), "quantiles": wquant(yv, wv)}
    res["sleep_note"] = "2022–2023 self-reported average hours; 2024 time-in-bed is a different construct and is excluded here."

    # 9. Grip strength (FG-P2-003 Task A): Korean strength anchor. NOT converted to 1RM.
    grip: dict = {"note": ("GRIP = max of the right/left 1st/2nd trials (kg). Survey coverage: 2022 age 10+, "
                           "2023 age 65+ (out of scope), 2024 age 40+. Primary = 2022 (all 18–64); 2024 40–64 is a check. "
                           "Grip is not converted to barbell 1RM here; any link needs data that measured both.")}
    for y, w in (("2022", "wt_itvex"), ("2024", "wt_itvex")):
        F = frames[y].copy()
        F["a10"] = band_of(F["age"], AGE10)
        base = F["pop"] & F["grip_cov"] & F["GRIP"].notna() & F[w].gt(0)
        gy: dict = {"coverage_n": {str(s): int((F["pop"] & F["grip_cov"] & (F.sex == s)).sum()) for s in (1, 2)},
                    "measured_n": {str(s): int((base & (F.sex == s)).sum()) for s in (1, 2)}, "cells": {}}
        for s in (1, 2):
            for lo, hi in AGE10:
                cell = base & (F.sex == s) & (F.a10 == f"{lo}-{hi}")
                n = int(cell.sum())
                if n < min_cell:
                    gy["cells"][f"{s}|{lo}-{hi}"] = {"n_unweighted": SUP}
                    continue
                yv, wv = F.loc[cell, "GRIP"].to_numpy(float), F.loc[cell, w].to_numpy(float)
                gy["cells"][f"{s}|{lo}-{hi}"] = {"n_unweighted": n, "mean": au.weighted_mean(yv, wv),
                                                 "sd": au.weighted_sd(yv, wv), "quantiles": wquant(yv, wv)}
            gy[f"reg_{s}"] = wls_fit(F, "GRIP", ["age", "HE_ht", "HE_wt"], w, base & (F.sex == s), min_cell)
        grip[y] = gy
    F22 = frames["2022"]
    for s in (1, 2):
        m = F22["pop"] & F22["bia_ok"] & F22["GRIP"].notna() & (F22.sex == s)
        grip["2022"][f"reg_ffm_{s}"] = wls_fit(F22, "GRIP", ["age", "BIA_FFM"], "wt_bia", m, min_cell)
        grip["2022"][f"reg_alm_{s}"] = wls_fit(F22, "GRIP", ["age", "ALM"], "wt_bia", m, min_cell)
        # grip by resistance-training days (descriptive association only)
        for d in (2, 3, 4, 5, 6):
            mm = F22["pop"] & F22["grip_cov"] & F22["GRIP"].notna() & (F22.sex == s) & (F22.BE5_1 == d) & F22.wt_itvex.gt(0)
            n = int(mm.sum())
            grip["2022"].setdefault("by_be5", {})[f"{s}|{d}"] = (
                {"n_unweighted": n, "mean": float(np.average(F22.loc[mm, "GRIP"], weights=F22.loc[mm, "wt_itvex"]))}
                if n >= min_cell else {"n_unweighted": SUP})
    res["grip"] = grip

    # 8. Nutrition (single-day recall) | S, age, W
    res["nutrition"] = {}
    for s in (1, 2):
        m = pop3 & (P3.sex == s)
        res["nutrition"][str(s)] = {"logEN": wls_fit(P3, "logEN", ["age", "HE_wt"], "wt_tot", m, min_cell),
                                    "logPROT": wls_fit(P3, "logPROT", ["age", "HE_wt"], "wt_tot", m, min_cell)}
        mm = m & P3[["logEN", "logPROT"]].notna().all(axis=1) & P3.wt_tot.gt(0)
        if mm.sum() >= min_cell:
            c = au.weighted_corr(P3.loc[mm, ["logEN", "logPROT"]], P3.loc[mm, "wt_tot"])
            res["nutrition"][str(s)]["corr_logEN_logPROT"] = float(c.iloc[0, 1])
    res["nutrition_note"] = ("Single-day 24-hour recall: the residual SD mixes between-person and within-person "
                             "day-to-day variance, so it OVERSTATES the spread of usual intake. Not identifiable from one day.")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=au.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-data-in-repo", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.allow_data_in_repo:
        au.assert_outside_repo(a.data_dir)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    frames, inputs = {}, {}
    for y in ("2022", "2023", "2024"):
        path = au.find_file(a.data_dir, cfg["files"][y])
        inputs[y] = {"file_name": path.name, "sha256": au.sha256(path)}
        frames[y] = prep_year(au.read_table(path), y)
    out = {"script": "fitgraph_knhanes_model_fit.py", "version": FIT_VERSION,
           "generated_at": _dt.datetime.now().isoformat(timespec="seconds"), "inputs": inputs,
           "population": "KNHANES 2022–2024, age 18–64, sex 1/2, BE5_1 in 2..6",
           "params": fit(frames, cfg["disclosure"]["min_cell_unweighted"])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote aggregate model parameters to {a.out}")
    print("Review before sharing. Aggregates only, by design.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
