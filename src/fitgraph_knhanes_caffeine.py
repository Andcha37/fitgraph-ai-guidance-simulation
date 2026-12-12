"""FitGraph research — FG-P2-003 Task C: caffeine intake from KNHANES 24-hour recall.
Aggregate output only.

The researcher runs this locally. It reads:
  * HN22_24RC / HN23_24RC / HN24_24RC (food-level 24-h recall, one row per food item)
  * HN22_ALL / HN23_ALL / HN24_ALL (person level: population filter, weights, body weight)
  * a caffeine content table: CSV with food_code, caffeine_mg_per_100g, status, source
It writes only aggregates. Cells need at least 30 respondents.

Caffeine content status (an unknown content is NEVER treated as 0 mg):
  measured       value from an allowed source (e.g., MFDS analysis, USDA FoodData Central, CC0)
  category       value borrowed from a similar food (assumption; flagged)
  zero_confirmed food confirmed to have no caffeine
  unknown        content not established. The food is counted separately, and a person with
                 unknown-content items gets a lower bound, not an exact total.
Foods not in the table are assumed caffeine-free ONLY IF their food group is listed in
--caffeine-free-groups. Otherwise they count as "not reviewed", and the report gives their
count and grams.

Guide §4-2-1 (p.226–228): N_FCODE (5-digit food code), NF_INTK (g eaten per food),
N_MEAL_T (HHMM; 8881/8882/8883 = am / pm / unknown), N_KINDG1 (food group; 21 = beverages).
The person key is ID. Weights: wt_tot (survey + exam + nutrition), since BE5_1 and HE_wt are used.
A single-day recall describes that day, not usual intake.

Usage:
  python src/fitgraph_knhanes_caffeine.py --data-dir C:/Users/user/fitgraph-research-data/knhanes \
      --content local/caffeine_content.csv --out results/knhanes_caffeine.json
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

CAF_VERSION = "0.1.0"
AGE10 = [(18, 29), (30, 39), (40, 49), (50, 64)]
DEFAULT_FREE_GROUPS: list[str] = []      # nothing is assumed caffeine-free by default
TIME_BINS = [(0, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]


def load_content(path: Path) -> pd.DataFrame:
    c = pd.read_csv(path, dtype={"food_code": str})
    need = {"food_code", "caffeine_mg_per_100g", "status", "source"}
    if not need <= set(c.columns):
        raise SystemExit(f"content table needs columns {sorted(need)}")
    c["food_code"] = c["food_code"].str.zfill(5)
    bad = c[(c.status != "unknown") & c.caffeine_mg_per_100g.isna()]
    if len(bad):
        raise SystemExit("non-unknown rows must have caffeine_mg_per_100g")
    if (c.status == "zero_confirmed").any() and (c.loc[c.status == "zero_confirmed", "caffeine_mg_per_100g"] != 0).any():
        raise SystemExit("zero_confirmed rows must be 0")
    return c.set_index("food_code")


def meal_hour(t: pd.Series) -> pd.Series:
    s = t.astype(str).str.strip().str.zfill(4)
    num = pd.to_numeric(s, errors="coerce")
    hh = (num // 100).where(num < 2400)
    return hh  # 8881/8882/8883 -> NaN (time not exact)


def person_caffeine(rc: pd.DataFrame, content: pd.DataFrame, free_groups: list[str]) -> pd.DataFrame:
    rc = rc.copy()
    rc["N_FCODE"] = rc["N_FCODE"].astype(str).str.strip().str.zfill(5)
    rc["NF_INTK"] = pd.to_numeric(rc["NF_INTK"], errors="coerce")
    st = rc["N_FCODE"].map(content["status"])
    val = rc["N_FCODE"].map(content["caffeine_mg_per_100g"])
    grp = rc.get("N_KINDG1", pd.Series(index=rc.index, dtype=object)).astype(str).str.zfill(2)
    st = st.where(st.notna(), np.where(grp.isin(free_groups), "assumed_free_group", "not_reviewed"))
    rc["status"] = st
    rc["mg"] = np.where(st.isin(["measured", "category", "zero_confirmed"]), rc["NF_INTK"] * val / 100.0, 0.0)
    rc["hour"] = meal_hour(rc.get("N_MEAL_T", pd.Series(index=rc.index, dtype=object)))
    g = rc.groupby("ID")
    out = pd.DataFrame({
        "caf_mg": g["mg"].sum(),
        "n_items": g.size(),
        "n_unknown": g["status"].apply(lambda s: int((s == "unknown").sum())),
        "n_not_reviewed": g["status"].apply(lambda s: int((s == "not_reviewed").sum())),
        "g_not_reviewed": rc[rc.status == "not_reviewed"].groupby("ID")["NF_INTK"].sum(),
        "n_category": g["status"].apply(lambda s: int((s == "category").sum())),
    }).fillna({"g_not_reviewed": 0.0})
    pos = rc[rc["mg"] > 0]
    first = pos.groupby("ID")["hour"].min()
    out["first_caf_hour"] = first
    out["caf_mg_by_bin"] = pos.groupby("ID").apply(
        lambda d: {f"{a:02d}-{b:02d}": float(d.loc[d.hour.between(a, b - 1e-9), "mg"].sum()) for a, b in TIME_BINS}
        | {"time_unknown": float(d.loc[d.hour.isna(), "mg"].sum())}, include_groups=False)
    out["status_person"] = np.where(out.n_unknown > 0, "lower_bound", np.where(out.n_not_reviewed > 0, "incomplete", "complete"))
    out.attrs["unknown_records"] = rc.loc[rc.status == "unknown", ["ID", "N_FCODE", "NF_INTK"]].copy()
    return out


def unknown_code_summary(recs: pd.DataFrame, pop_ids: set, min_cell: int) -> dict:
    """Aggregate intake (g) per unknown-content food code among population members, to help
    decide each code's unit (e.g., coffee beans vs brewed coffee). Codes with fewer than
    min_cell persons are suppressed."""
    r = recs[recs.ID.isin(pop_ids)]
    out = {}
    for code, g in r.groupby("N_FCODE"):
        npers = g.ID.nunique()
        if npers < min_cell:
            out[code] = {"n_persons": au.SUPPRESSED}
            continue
        per = g.groupby("ID")["NF_INTK"].sum()
        out[code] = {"n_persons": int(npers), "n_records": int(len(g)),
                     "record_g_p10_p50_p90": [float(x) for x in np.nanpercentile(g.NF_INTK, [10, 50, 90])],
                     "person_g_p50": float(per.median())}
    return out


def summarize(df: pd.DataFrame, mask: pd.Series, w: str, min_cell: int) -> dict:
    m = mask & df[w].gt(0)
    n = int(m.sum())
    if n < min_cell:
        return {"n_unweighted": au.SUPPRESSED}
    wv = df.loc[m, w]
    y = df.loc[m, "caf_mg"]
    cons = y > 0
    out = {"n_unweighted": n,
           "p_consumer": float(wv[cons].sum() / wv.sum()),
           "p_lower_bound": float(wv[df.loc[m, "status_person"] == "lower_bound"].sum() / wv.sum()),
           "p_incomplete": float(wv[df.loc[m, "status_person"] == "incomplete"].sum() / wv.sum()),
           "mean_mg_all": float(np.average(y, weights=wv))}
    nc = int(cons.sum())
    if nc >= min_cell:
        yc, wc = y[cons].to_numpy(float), wv[cons].to_numpy(float)
        ly = np.log(yc)
        out["consumer"] = {"n_unweighted": nc, "mean_mg": au.weighted_mean(yc, wc),
                           "quantiles_mg": dict(zip(["p10", "p25", "p50", "p75", "p90"],
                                                    au.weighted_quantiles(yc, wc, [.1, .25, .5, .75, .9]))),
                           "lognormal_mu": au.weighted_mean(ly, wc), "lognormal_sigma": au.weighted_sd(ly, wc)}
        if "HE_wt" in df:
            mk = cons & df.loc[m, "HE_wt"].gt(0)
            if int(mk.sum()) >= min_cell:
                r = (y[mk] / df.loc[m, "HE_wt"][mk]).to_numpy(float)
                out["consumer"]["mg_per_kg_p50"] = au.weighted_quantiles(r, wv[mk].to_numpy(float), [.5])[0]
        fh = df.loc[m, "first_caf_hour"][cons]
        known = fh.notna()
        if int(known.sum()) >= min_cell:
            out["first_intake_hour_share"] = {f"{a:02d}-{b:02d}": float(wv[cons][known][fh[known].between(a, b - 1e-9)].sum() / wv[cons][known].sum())
                                              for a, b in TIME_BINS}
            out["first_intake_time_unknown_share"] = float(wv[cons][~known].sum() / wv[cons].sum())
    else:
        out["consumer"] = {"n_unweighted": au.SUPPRESSED}
    return out


def run(person_frames: dict[str, pd.DataFrame], rc_frames: dict[str, pd.DataFrame], content: pd.DataFrame,
        free_groups: list[str], min_cell: int = 30) -> dict:
    parts, unk = [], []
    for y in person_frames:
        P = au.normalize_columns(person_frames[y], ["ID", "age", "sex", "BE5_1", "wt_tot", "HE_wt", "psu"])
        P = P[[c for c in ["ID", "age", "sex", "BE5_1", "wt_tot", "HE_wt", "psu"] if c in P]].copy()
        for c in ("age", "sex", "BE5_1", "wt_tot", "HE_wt"):
            P[c] = pd.to_numeric(P[c], errors="coerce")
        rc = au.normalize_columns(rc_frames[y], ["ID", "N_FCODE", "NF_INTK", "N_MEAL_T", "N_KINDG1"])
        pc = person_caffeine(rc, content, free_groups)
        unk.append(pc.attrs.get("unknown_records", pd.DataFrame()))
        P = P.merge(pc, left_on="ID", right_index=True, how="left")
        P["in_recall"] = P["n_items"].notna()
        P["year"] = y
        parts.append(P)
    cnt = {y: d["psu"].nunique() for y, d in zip(person_frames, parts)}
    tot = sum(cnt.values())
    for d in parts:
        d["wt_tot"] = d["wt_tot"] * cnt[d["year"].iloc[0]] / tot
    D = pd.concat(parts, ignore_index=True)
    pop = D.age.between(18, 64) & D.sex.isin([1, 2]) & D.BE5_1.isin([2, 3, 4, 5, 6]) & D.in_recall
    res = {"population_in_recall": int(pop.sum()),
           "population_not_in_recall": int((D.age.between(18, 64) & D.sex.isin([1, 2]) & D.BE5_1.isin([2, 3, 4, 5, 6]) & ~D.in_recall).sum()),
           "content_table": {"rows": int(len(content)), "by_status": content.status.value_counts().to_dict()},
           "overall": summarize(D, pop, "wt_tot", min_cell), "by_sex_age": {}, "by_be5": {}}
    for s in (1, 2):
        for lo, hi in AGE10:
            res["by_sex_age"][f"{s}|{lo}-{hi}"] = summarize(D, pop & (D.sex == s) & D.age.between(lo, hi), "wt_tot", min_cell)
        for d in (2, 3, 4, 5, 6):
            res["by_be5"][f"{s}|{d}"] = summarize(D, pop & (D.sex == s) & (D.BE5_1 == d), "wt_tot", min_cell)
    nr = D.loc[pop]
    res["not_reviewed_items_total"] = int(nr.n_not_reviewed.sum())
    if unk:
        res["unknown_code_intake"] = unknown_code_summary(pd.concat(unk, ignore_index=True), set(D.loc[pop, "ID"]), min_cell)
    res["note"] = ("Single-day 24-h recall: consumer share and amounts describe one day, not habitual use. "
                   "lower_bound = person has unknown-content items; incomplete = person has unreviewed foods.")
    return res


RC_COLS = ["ID", "N_FCODE", "NF_INTK", "N_MEAL_T", "N_KINDG1"]


def read_rc(path: Path) -> pd.DataFrame:
    """Read a large 24RC file in chunks, keeping only the needed columns (memory-safe)."""
    if path.suffix.lower() != ".sas7bdat":
        return au.read_table(path)
    keep = []
    for ch in pd.read_sas(path, format="sas7bdat", encoding=None, chunksize=200_000):
        ch = au.normalize_columns(ch, RC_COLS)
        ch = ch[[c for c in RC_COLS if c in ch.columns]]
        keep.append(au.decode_byte_columns(ch))
    return pd.concat(keep, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--content", required=True, type=Path)
    ap.add_argument("--caffeine-free-groups", nargs="*", default=DEFAULT_FREE_GROUPS)
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-data-in-repo", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not a.allow_data_in_repo:
        au.assert_outside_repo(a.data_dir)
    content = load_content(a.content)
    pf, rf = {}, {}
    for y in a.years:
        yy = y[2:]
        pf[y] = au.read_table(au.find_file(a.data_dir, f"HN{yy}_ALL"))
        rf[y] = read_rc(au.find_file(a.data_dir, f"HN{yy}_24RC"))
    res = run(pf, rf, content, a.caffeine_free_groups)
    out = {"script": "fitgraph_knhanes_caffeine.py", "version": CAF_VERSION, "years": a.years, "result": res}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"Wrote aggregate caffeine report to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
