"""FitGraph research — FG-P2-003-3 Workstream B (the researcher runs it locally): KNHANES daily macronutrient
joint distribution. Aggregate output only (counts >= 30, coefficients, residual quantiles, correlations,
2024 holdout comparison metrics). No rows, IDs or min/max values are written.

Reads HN22/23/24_ALL (N_EN, N_CHO, N_PROT, N_FAT, wt_tot, sex, age, BE5_1, HE_wt) and, for meal events,
HN22/23/24_24RC (N_MEAL_T and the per-food nutrient columns NF_EN, NF_CHO, NF_PROT, NF_FAT when present).
Fit: 2022-2023 (wt_tot pooled by PSU share = 1/2 each). Temporal check: 2024 (already used in earlier tasks,
so not a new independent test). Plan: docs/validation_003_3.md section B.

  python src/fitgraph_knhanes_nutrition_joint.py --data-dir C:/Users/user/fitgraph-research-data/knhanes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitgraph_knhanes_audit as au  # noqa: E402
import nutrition_joint as nj  # noqa: E402

FN_VERSION = "0.1.0"
COLS = ["ID", "sex", "age", "BE5_1", "HE_wt", "HE_ht", "wt_tot", "psu", "N_EN", "N_CHO", "N_PROT", "N_FAT"]
AGE10 = [(18, 29), (30, 39), (40, 49), (50, 64)]
MIN = 30
TIME_BINS = [(0, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]


def prep(frames: dict) -> pd.DataFrame:
    parts = []
    for y, df in frames.items():
        d = au.normalize_columns(df, COLS)
        d = d[[c for c in COLS if c in d]].copy()
        for c in COLS:
            if c not in d:
                d[c] = np.nan
            elif c not in ("ID", "psu"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
        d["year"] = y
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    D = D[D.age.between(18, 64) & D.sex.isin([1, 2]) & D.BE5_1.isin([2, 3, 4, 5, 6])].copy()
    return D.rename(columns={"N_EN": "E", "N_CHO": "C", "N_PROT": "P", "N_FAT": "F"})


def data_summary(D: pd.DataFrame) -> dict:
    out = {}
    for y in sorted(D.year.unique()):
        d = D[D.year == y]
        cc = d[["E", "C", "P", "F"]].notna().all(axis=1) & d.wt_tot.gt(0) & d.HE_wt.gt(0)
        x = d[cc]
        w = x.wt_tot.to_numpy(float)
        comp = nj.composition(x.E, x.C, x.P, x.F)
        r = {"n_population": int(len(d)), "n_complete_case": int(cc.sum()), "nonresponse_share": float(1 - cc.mean()),
             "zero_share": {c: float((x[c] == 0).mean()) for c in ("E", "C", "P", "F")},
             "share_E_below_500": float((x.E < 500).mean()), "share_E_above_5000": float((x.E > 5000).mean()),
             "delta_ratio_quantiles": dict(zip(["p05", "p25", "p50", "p75", "p95"],
                                               nj.wquant(comp["delta_ratio"][np.isfinite(comp["delta_ratio"])], w[np.isfinite(comp["delta_ratio"])],
                                                         [.05, .25, .5, .75, .95]).tolist())),
             "share_delta_negative": float(np.average(comp["delta"] < 0, weights=w))}
        out[y] = r
    return out


def cells(d: pd.DataFrame):
    yield "overall", np.ones(len(d), bool)
    for s in (1, 2):
        yield f"{s}", (d.sex == s).to_numpy()
        for lo, hi in AGE10:
            yield f"{s}|{lo}-{hi}", ((d.sex == s) & d.age.between(lo, hi)).to_numpy()


def holdout(params: dict, ho: pd.DataFrame, k: int = 20, seed: int = 20261129) -> dict:
    res = {}
    obs_f = nj.to_eval_frame(ho.E, ho.C, ho.P, ho.F, ho.HE_wt)
    w = ho.wt_tot.to_numpy(float)
    rng = np.random.default_rng(seed)
    rep = np.repeat(np.arange(len(ho)), k)
    for model, kind in (("N1", "emp"), ("N1", "mvn"), ("N2", "emp")):
        g = nj.generate(params, ho.sex.to_numpy()[rep], ho.age.to_numpy()[rep], ho.HE_wt.to_numpy()[rep], rng, model, kind)
        gen_f = nj.to_eval_frame(g.N_EN_singleday, g.N_CHO_singleday, g.N_PROT_singleday, g.N_FAT_singleday, ho.HE_wt.to_numpy()[rep])
        out, npass, ntot = {}, 0, 0
        for name, m in cells(ho):
            if m.sum() < MIN:
                out[name] = {"status": "NOT_EVALUATED (n<30)"}
                continue
            mr = m[rep]
            o = nj.summary_stats(obs_f[m].reset_index(drop=True), w[m])
            gg = nj.summary_stats(gen_f[mr].reset_index(drop=True), w[rep][mr])
            c = nj.compare(o, gg)
            out[name] = {"n": int(m.sum()), **c, "obs_mean_E": o["E"]["mean"], "gen_mean_E": gg["E"]["mean"]}
            ntot += 1
            npass += int(c["pass"])
        res[f"{model}_{kind}"] = {"cells": out, "cells_pass": npass, "cells_evaluated": ntot, "redraws": g.attrs.get("redraws", 0)}
    best = max(res, key=lambda m: (res[m]["cells_pass"], m.startswith("N1")))
    res["selected"] = best
    res["rule"] = "most cells passing (N-cell and N-corr); ties go to N1"
    return res


def meal_events(rc: pd.DataFrame, D: pd.DataFrame) -> dict:
    need = {"NF_EN", "NF_CHO", "NF_PROT", "NF_FAT"}
    rc = au.normalize_columns(rc, ["ID", "year", "N_MEAL_T"] + sorted(need))
    if not need <= set(rc.columns):
        return {"status": "NOT_EVALUATED: 24RC nutrient columns not found", "columns_present": sorted(set(rc.columns) & need)}
    r = rc.merge(D[["year", "ID", "E", "wt_tot"]], on=["year", "ID"], how="inner")
    for c in need:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    t = pd.to_numeric(r.N_MEAL_T, errors="coerce")
    hh, mm = t // 100, t % 100
    valid = hh.between(0, 23) & mm.between(0, 59)
    r["occ"] = np.where(valid, t.astype("Int64").astype(str), "unknown_" + t.astype("Int64").astype(str))
    r["hour"] = hh.where(valid)
    g = r.groupby(["year", "ID", "occ"]).agg(en=("NF_EN", "sum"), hour=("hour", "first"), w=("wt_tot", "first")).reset_index()
    day = g.groupby(["year", "ID"]).agg(n_occ=("occ", "size"), en=("en", "sum"), w=("w", "first")).reset_index()
    day = day.merge(D[["year", "ID", "E"]], on=["year", "ID"])
    out = {"n_person_days": int(len(day)),
           "day_sum_vs_N_EN_rel_diff_p50": float(np.nanmedian(np.abs(day.en - day.E) / day.E)),
           "share_day_sum_within_1pct": float((np.abs(day.en - day.E) / day.E <= 0.01).mean())}
    k = day.n_occ.clip(upper=7)
    out["occasions_per_day_p"] = {str(int(v)): float(day.w[k == v].sum() / day.w.sum()) for v in sorted(k.unique()) if (k == v).sum() >= MIN}
    lab = pd.Series("time_unknown", index=g.index)
    for lo, hi in TIME_BINS:
        lab[g.hour.between(lo, hi - 1e-9)] = f"{lo:02d}-{hi:02d}"
    out["occasion_hour_bin_p"] = {b: float(g.w[lab == b].sum() / g.w.sum()) for b in lab.unique() if (lab == b).sum() >= MIN}
    g = g.merge(day[["year", "ID", "en"]].rename(columns={"en": "day_en"}), on=["year", "ID"])
    g["share"] = g.en / g.day_en
    out["energy_share_by_hour_bin"] = {b: float(np.average(g.share[lab == b], weights=g.w[lab == b])) for b in lab.unique() if (lab == b).sum() >= MIN}
    out["note"] = "Eating occasion = distinct recorded time (N_MEAL_T) in one recall day; special codes kept as unknown-time occasions."
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/v003_3/nutrition_joint.json"))
    ap.add_argument("--skip-meals", action="store_true")
    a = ap.parse_args(argv)
    au.assert_outside_repo(a.data_dir)
    frames = {y: au.read_table(au.find_file(a.data_dir, f"HN{y[2:]}_ALL")) for y in ("2022", "2023", "2024")}
    D = prep(frames)
    res = {"script": "fitgraph_knhanes_nutrition_joint.py", "version": FN_VERSION, "data": data_summary(D)}
    cc = D[["E", "C", "P", "F", "HE_wt", "wt_tot"]].notna().all(axis=1) & D.wt_tot.gt(0) & D.HE_wt.gt(0)
    fitd = D[cc & D.year.isin(["2022", "2023"])].copy()
    fitd["wt_tot"] = fitd.wt_tot / 2.0
    params = nj.fit(fitd)
    for s in ("1", "2"):
        if params["by_sex"][s]["zero_share_excluded"] >= 0.005:
            params["by_sex"][s]["zero_policy_status"] = "NOT_EVALUATED: zero share >= 0.5% needs a hurdle"
    res["params"] = {**params, "source": "KNHANES 2022-2023 complete-case, wt_tot", "scope": "single-day recall, not usual intake"}
    ho = D[cc & (D.year == "2024")].copy()
    ho = ho[(ho.C > 0) & (ho.P > 0) & (ho.F > 0) & (ho.E > 0)]
    res["holdout_2024"] = holdout(params, ho)
    if not a.skip_meals:
        try:
            rcs = []
            for y in ("2022", "2023", "2024"):
                path = au.find_file(a.data_dir, f"HN{y[2:]}_24RC")
                keep = []
                for ch in pd.read_sas(path, format="sas7bdat", encoding=None, chunksize=200_000):
                    ch = au.normalize_columns(ch, ["ID", "N_MEAL_T", "NF_EN", "NF_CHO", "NF_PROT", "NF_FAT"])
                    keep.append(au.decode_byte_columns(ch[[c for c in ["ID", "N_MEAL_T", "NF_EN", "NF_CHO", "NF_PROT", "NF_FAT"] if c in ch]]))
                r = pd.concat(keep, ignore_index=True)
                r["year"] = y
                rcs.append(r)
            res["meal_events"] = meal_events(pd.concat(rcs, ignore_index=True), D[cc])
        except Exception as e:  # meal events are optional; keep the main result
            res["meal_events"] = {"status": f"NOT_EVALUATED: {type(e).__name__}: {e}"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"selected": res["holdout_2024"]["selected"],
                      **{k: f"{v['cells_pass']}/{v['cells_evaluated']}" for k, v in res["holdout_2024"].items() if isinstance(v, dict)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
