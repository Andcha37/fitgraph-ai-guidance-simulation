"""FitGraph research — KNHANES 제9기 aggregate-only audit (FG-P2-001).

Run this locally, by the researcher, on officially downloaded KNHANES raw files.

Privacy contract (see Notion design doc §20):
  * Reads raw files only from --data-dir, which must sit OUTSIDE this repository.
  * Writes ONLY aggregates to --out: counts, weighted means, SEs, quantiles,
    proportions, correlations. Never row-level values, IDs, min/max, or cells
    with fewer than `min_cell_unweighted` respondents.
  * Prints nothing about the data to the terminal, only where the output went.
    Review the JSON yourself before sharing it with anyone, including an AI tool.

Usage:
  python src/fitgraph_knhanes_audit.py --data-dir C:/Users/user/fitgraph-research-data/knhanes \
      --years 2022 2023 2024 --out results/knhanes_audit.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_VERSION = "0.2.0"  # + sex x age strata, derived sleep variables, faster SE
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "knhanes_variables.json"
SUPPORTED_EXT = (".sas7bdat", ".sav", ".csv")
SUPPRESSED = "suppressed(n<min_cell)"


# --------------------------------------------------------------------------- io
def find_file(data_dir: Path, stem: str) -> Path:
    for ext in SUPPORTED_EXT:
        for cand in (data_dir / f"{stem}{ext}", data_dir / f"{stem.lower()}{ext}"):
            if cand.exists():
                return cand
    raise FileNotFoundError(f"{stem} with one of {SUPPORTED_EXT} not found in data dir")


def read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".sas7bdat":
        # KNHANES SAS files contain Korean free-text fields, and some are cut off in
        # the middle of a multibyte character, so strict cp949 decoding fails.
        # Read raw bytes and decode leniently. The analysis only uses numeric
        # variables plus the ID and psu codes.
        df = pd.read_sas(path, format="sas7bdat", encoding=None)
        df = decode_byte_columns(df)
    elif ext == ".sav":
        try:
            import pyreadstat  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise SystemExit("Reading .sav needs pyreadstat (pip install pyreadstat), or use the SAS file") from e
        df = pd.read_spss(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    return df


def decode_byte_columns(df: pd.DataFrame, encoding: str = "cp949") -> pd.DataFrame:
    """Decode bytes-valued object columns, replacing undecodable byte sequences."""
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna()
            if len(sample) and isinstance(sample.iloc[0], (bytes, bytearray)):
                df[c] = df[c].map(lambda v: v.decode(encoding, errors="replace").strip()
                                  if isinstance(v, (bytes, bytearray)) else v)
    return df


def normalize_columns(df: pd.DataFrame, wanted: list[str]) -> pd.DataFrame:
    """Map case-insensitive raw column names onto the configured spelling."""
    lower = {c.lower(): c for c in df.columns}
    rename = {lower[w.lower()]: w for w in wanted if w.lower() in lower and lower[w.lower()] != w}
    return df.rename(columns=rename)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_outside_repo(data_dir: Path) -> None:
    d = data_dir.resolve()
    if d == REPO_ROOT or REPO_ROOT in d.parents:
        raise SystemExit("Refusing to run: --data-dir is inside the research repository. Move raw data outside it.")


# ---------------------------------------------------------------- statistics
def _clean(y: pd.Series, special: list) -> pd.Series:
    y = pd.to_numeric(y, errors="coerce")
    if special:
        y = y.mask(y.isin(special))
    return y.astype(float)


def weighted_mean(y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * y) / np.sum(w))


def weighted_quantiles(y: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(y)
    y, w = y[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= np.sum(w)
    return [float(np.interp(q, cw, y)) for q in qs]


def weighted_sd(y: np.ndarray, w: np.ndarray) -> float:
    m = weighted_mean(y, w)
    return float(math.sqrt(np.sum(w * (y - m) ** 2) / np.sum(w)))


def taylor_se_domain_mean(y: pd.Series, w: pd.Series, domain: pd.Series,
                          strata: pd.Series, psu: pd.Series,
                          idx: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[float | None, int]:
    """Linearization SE of a domain (subpopulation) mean under a stratified
    cluster design, with PSUs treated as sampled with replacement within strata.

    The full sample is used and units outside the domain contribute zero.
    That is the correct domain-estimation approach: it does not subset the design.
    Returns (se, number_of_single_psu_strata_skipped).
    """
    d = (domain & y.notna() & w.notna()).astype(float).to_numpy()
    yv = np.nan_to_num(y.to_numpy(dtype=float))
    wv = np.nan_to_num(w.to_numpy(dtype=float))
    W = np.sum(d * wv)
    if W <= 0:
        return None, 0
    ybar = np.sum(d * wv * yv) / W
    z = d * wv * (yv - ybar) / W
    psu_idx, psu_stratum = idx if idx is not None else design_index(strata, psu)
    psu_tot = np.bincount(psu_idx, weights=z, minlength=len(psu_stratum))
    n_h = np.bincount(psu_stratum)
    sum_h = np.bincount(psu_stratum, weights=psu_tot, minlength=len(n_h))
    mean_h = np.divide(sum_h, n_h, out=np.zeros_like(sum_h), where=n_h > 0)
    dev2 = np.bincount(psu_stratum, weights=(psu_tot - mean_h[psu_stratum]) ** 2, minlength=len(n_h))
    ok = n_h >= 2
    var = float(np.sum(n_h[ok] / (n_h[ok] - 1) * dev2[ok]))
    lonely = int(np.sum(n_h == 1))
    return float(math.sqrt(var)), lonely


def design_index(strata: pd.Series, psu: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Map each row to a PSU index, and each PSU to its stratum index.
    PSUs are identified within strata. Compute this once per data frame."""
    h_codes, _ = pd.factorize(strata.astype(str).to_numpy(), sort=True)
    c_codes, c_uniq = pd.factorize(psu.astype(str).to_numpy(), sort=True)
    pair = h_codes.astype(np.int64) * (len(c_uniq) + 1) + c_codes
    psu_idx, uniq_pair = pd.factorize(pair, sort=False)
    psu_stratum = (np.asarray(uniq_pair) // (len(c_uniq) + 1)).astype(int)
    return psu_idx, psu_stratum


def weighted_corr(df: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    x = df.to_numpy(dtype=float)
    wv = w.to_numpy(dtype=float)
    m = np.sum(x * wv[:, None], axis=0) / np.sum(wv)
    xc = x - m
    cov = (xc * wv[:, None]).T @ xc / np.sum(wv)
    sd = np.sqrt(np.diag(cov))
    return pd.DataFrame(cov / np.outer(sd, sd), index=df.columns, columns=df.columns)


# ------------------------------------------------------------------- summaries
def summarize_continuous(y: pd.Series, w: pd.Series, domain: pd.Series, design: dict,
                         df: pd.DataFrame, qs: list[float], min_cell: int) -> dict:
    mask = domain & y.notna() & w.notna() & (w > 0)
    n = int(mask.sum())
    out = {"n_unweighted": n, "n_missing_in_domain": int((domain & y.isna()).sum())}
    if n < min_cell:
        out["status"] = SUPPRESSED
        return out
    yv, wv = y[mask].to_numpy(float), w[mask].to_numpy(float)
    out["weighted_mean"] = weighted_mean(yv, wv)
    out["weighted_sd"] = weighted_sd(yv, wv)
    out["weighted_quantiles"] = dict(zip([f"p{int(q * 100)}" for q in qs], weighted_quantiles(yv, wv, qs)))
    if design["strata"] in df and design["psu"] in df:
        idx = df.attrs.get("_design_idx")
        se, lonely = taylor_se_domain_mean(y, w, domain, df[design["strata"]], df[design["psu"]], idx)
        out["se_linearization"] = se
        out["single_psu_strata_skipped"] = lonely
    else:
        out["se_linearization"] = None
        out["se_note"] = "strata/psu columns missing; design-based SE not computed"
    return out


def summarize_categorical(y: pd.Series, w: pd.Series, domain: pd.Series, codes: list,
                          min_cell: int) -> dict:
    mask = domain & y.notna() & w.notna() & (w > 0)
    n = int(mask.sum())
    out = {"n_unweighted": n, "categories": {}}
    if n < min_cell:
        out["status"] = SUPPRESSED
        return out
    wt = w[mask].sum()
    for c in codes:
        cm = mask & (y == c)
        k = int(cm.sum())
        if k < min_cell:
            out["categories"][str(c)] = {"status": SUPPRESSED}
        else:
            out["categories"][str(c)] = {"n_unweighted": k, "weighted_prop": float(w[cm].sum() / wt)}
    return out


def count_cell(n: int, min_cell: int):
    return n if n >= min_cell else SUPPRESSED


# ------------------------------------------------------------------ main audit
def wanted_columns(cfg: dict, year: str) -> list[str]:
    pf, design, wmap = cfg["population_filter"], cfg["design"], cfg["weights"]
    wanted = [pf["age_var"], pf["sex_var"], pf["rt_var"], *design.values(),
              *[v for k, v in wmap.items() if not k.startswith("_")]]
    for dom in cfg["domains"].values():
        wanted += list(dom.get("vars", {}).keys()) + list(dom.get("categorical", {}).keys())
        wanted += list(dom.get("by_year", {}).get(year, {}).keys())
        wanted += list(dom.get("weight_by_year", {}).values())
        if "participation_var" in dom:
            wanted.append(dom["participation_var"])
    return list(dict.fromkeys(wanted))


def resolve_weight(dom: dict, wmap: dict, year: str) -> str:
    return dom.get("weight_by_year", {}).get(year) or wmap[dom["weight"]]


def audit_year(df: pd.DataFrame, year: str, cfg: dict, domains: list[str] | None = None) -> dict:
    pf, design, wmap = cfg["population_filter"], cfg["design"], cfg["weights"]
    disc = cfg["disclosure"]
    min_cell, qs = disc["min_cell_unweighted"], disc["quantiles"]

    wanted = wanted_columns(cfg, year)
    df = normalize_columns(df, wanted)
    if design["strata"] in df and design["psu"] in df:
        df.attrs["_design_idx"] = design_index(df[design["strata"]], df[design["psu"]])

    res: dict = {"schema": {"n_rows": int(len(df)), "n_columns": int(df.shape[1]),
                            "configured_vars": {}}}
    for v in wanted:
        if v in df:
            res["schema"]["configured_vars"][v] = {"present": True, "dtype": str(df[v].dtype),
                                                    "n_nonnull": int(df[v].notna().sum())}
        else:
            res["schema"]["configured_vars"][v] = {"present": False}
    if design["id"] in df:
        res["schema"]["id_duplicates"] = int(df[design["id"]].duplicated().sum())

    # population filter, step by step (counts only)
    age = pd.to_numeric(df.get(pf["age_var"]), errors="coerce")
    sex = pd.to_numeric(df.get(pf["sex_var"]), errors="coerce")
    rt = pd.to_numeric(df.get(pf["rt_var"]), errors="coerce")
    s_age = age.between(pf["age_min"], pf["age_max"])
    s_sex = s_age & sex.isin(pf["sex_valid"])
    s_rt = s_sex & rt.isin(pf["rt_valid"])
    rt_codes_in_age_sex = {str(c): count_cell(int((s_sex & (rt == c)).sum()), min_cell)
                           for c in [1, 2, 3, 4, 5, 6, 8, 9]}
    rt_codes_in_age_sex["missing"] = count_cell(int((s_sex & rt.isna()).sum()), min_cell)
    res["filter"] = {
        "n_total": int(len(df)),
        "n_age_18_64": int(s_age.sum()),
        "n_age_sex_valid": int(s_sex.sum()),
        "n_population": int(s_rt.sum()),
        "rt_code_counts_within_age_sex": rt_codes_in_age_sex,
        "age18_total": count_cell(int((age == 18).sum()), min_cell),
        "age18_rt_valid_response": count_cell(int(((age == 18) & rt.isin([1, 2, 3, 4, 5, 6])).sum()), min_cell),
        "population_by_sex": {str(int(s)): count_cell(int((s_rt & (sex == s)).sum()), min_cell)
                              for s in pf["sex_valid"]},
    }
    pop = s_rt.fillna(False)

    # domains
    res["domains"] = {}
    for name, dom in cfg["domains"].items():
        if domains is not None and name not in domains:
            continue
        wvar = resolve_weight(dom, wmap, year)
        dres: dict = {"weight_var": wvar}
        if year in dom.get("weight_by_year", {}) and dom.get("_weight_note"):
            dres["weight_note"] = dom["_weight_note"]
        if wvar not in df:
            dres["status"] = f"weight column {wvar} not present in {year}; domain skipped (TODO_VERIFY weight)"
            res["domains"][name] = dres
            continue
        w = pd.to_numeric(df[wvar], errors="coerce")
        domain = pop & w.notna() & (w > 0)

        if "participation_var" in dom and dom["participation_var"] in df:
            part = pd.to_numeric(df[dom["participation_var"]], errors="coerce")
            dres["participation_within_population"] = {
                str(int(c)): count_cell(int((pop & (part == c)).sum()), min_cell)
                for c in sorted(part[pop].dropna().unique())}
            dres["participation_missing"] = count_cell(int((pop & part.isna()).sum()), min_cell)
            domain = domain & (part == dom["participation_measured"])
            lo, hi = dom.get("age_coverage", {}).get(year, [0, 200])
            dres["age_coverage_configured"] = [lo, hi]
            dres["population_outside_age_coverage"] = count_cell(int((pop & ~age.between(lo, hi)).sum()), min_cell)

        vars_ = dict(dom.get("vars", {}))
        vars_.update(dom.get("by_year", {}).get(year, {}))
        cols: dict[str, pd.Series] = {}      # analysed (non-clock) variables
        raw: dict[str, pd.Series] = {}       # every cleaned input, incl. clock parts
        dres["variables"] = {}
        for v, meta in vars_.items():
            if v not in df:
                dres["variables"][v] = {"present": False}
                continue
            y = _clean(df[v], meta.get("special_missing", []))
            raw[v] = y
            n_special = int(pd.to_numeric(df[v], errors="coerce").isin(meta.get("special_missing", [])).sum()) if meta.get("special_missing") else 0
            if meta.get("clock"):
                # Clock components wrap around midnight, so means are meaningless.
                # They're reported only through derived variables.
                dres["variables"][v] = {"label": meta.get("label"), "clock_component": True,
                                        "n_valid_in_domain": int((domain & y.notna()).sum()),
                                        "n_special_missing_all_rows": count_cell(n_special, min_cell) if n_special else 0}
                continue
            cols[v] = y
            s = summarize_continuous(y, w, domain, design, df, qs, min_cell)
            s.update({"label": meta.get("label"), "unit": meta.get("unit"),
                      "n_special_missing_all_rows": count_cell(n_special, min_cell) if n_special else 0})
            dres["variables"][v] = s
        derived = dict(dom.get("derived", {}))
        derived.update(dom.get("derived_by_year", {}).get(year, {}))
        for dv, meta in derived.items():
            y = compute_derived(meta, raw)
            if y is None:
                continue
            cols[dv] = y
            raw[dv] = y
            s = summarize_continuous(y, w, domain, design, df, qs, min_cell)
            s.update({"label": meta.get("label"), "unit": meta.get("unit"), "derived": True,
                      "kind": meta.get("kind", "sum_of")})
            dres["variables"][dv] = s
        raw.update(cols)
        cats: dict[str, tuple[pd.Series, list]] = {}
        for v, meta in dom.get("categorical", {}).items():
            if v not in df:
                dres["variables"][v] = {"present": False}
                continue
            y = _clean(df[v], meta.get("special_missing", []))
            cats[v] = (y, meta["codes"])
            s = summarize_categorical(y, w, domain, meta["codes"], min_cell)
            s["label"] = meta.get("label")
            dres["variables"][v] = s
        corr = corr_block(cols, w, domain, min_cell)
        if corr is not None:
            dres["weighted_correlation_complete_cases"] = corr

        # stratified summaries (sex, and sex x age band)
        strata = {}
        for sname, smask in strata_masks(sex, age, cfg).items():
            sd = domain & smask
            st: dict = {"n_unweighted": count_cell(int(sd.sum()), min_cell), "variables": {}}
            if int(sd.sum()) >= min_cell:
                for v, y in cols.items():
                    st["variables"][v] = summarize_continuous(y, w, sd, design, df, qs, min_cell)
                for v, (y, codes) in cats.items():
                    st["variables"][v] = summarize_categorical(y, w, sd, codes, min_cell)
                if "|" not in sname:   # correlations only at the sex level (enough n)
                    c = corr_block(cols, w, sd, min_cell)
                    if c is not None:
                        st["weighted_correlation_complete_cases"] = c
            strata[sname] = st
        dres["by_stratum"] = strata
        res["domains"][name] = dres
    return res


def corr_block(cols: dict, w: pd.Series, domain: pd.Series, min_cell: int) -> dict | None:
    if len(cols) < 2:
        return None
    cdf = pd.DataFrame(cols)
    cm = domain & cdf.notna().all(axis=1)
    n_cc = int(cm.sum())
    if n_cc < min_cell:
        return {"status": SUPPRESSED}
    corr = weighted_corr(cdf[cm], w[cm])
    return {"n_unweighted": n_cc, "matrix": json.loads(corr.round(6).to_json())}


def strata_masks(sex: pd.Series, age: pd.Series, cfg: dict) -> dict[str, pd.Series]:
    st = cfg.get("strata", {})
    bands = st.get("age_bands", [])
    out: dict[str, pd.Series] = {}
    for s in cfg["population_filter"]["sex_valid"]:
        out[f"sex={s}"] = (sex == s).fillna(False)
        for lo, hi in bands:
            out[f"sex={s}|age={lo}-{hi}"] = ((sex == s) & age.between(lo, hi)).fillna(False)
    return out


def _clock_hours(h: pd.Series, m: pd.Series) -> pd.Series:
    return (h + m / 60.0) % 24.0


def compute_derived(meta: dict, src: dict[str, pd.Series]) -> pd.Series | None:
    """Derived variables. Returns None if inputs are missing.

    kinds:
      sum_of        : plain sum (e.g. appendicular lean mass)
      sleep_duration: (wake - bed) wrapped to [0, 24) hours, from hour/minute parts
      clock_shift   : clock time as hours after `origin` (default 18:00), avoiding the midnight wrap
      weekly_mean   : (5 * weekday + 2 * weekend) / 7
    """
    need = (meta.get("sum_of") or meta.get("parts") or
            [meta.get(k) for k in ("bed_h", "bed_m", "wake_h", "wake_m", "h", "m") if meta.get(k)])
    if not need or not all(p in src for p in need):
        return None
    kind = meta.get("kind", "sum_of" if "sum_of" in meta else None)
    if kind == "sum_of":
        return sum(src[p] for p in meta["sum_of"])
    if kind == "sleep_duration":
        bed = _clock_hours(src[meta["bed_h"]], src[meta["bed_m"]])
        wake = _clock_hours(src[meta["wake_h"]], src[meta["wake_m"]])
        return (wake - bed) % 24.0
    if kind == "clock_shift":
        t = _clock_hours(src[meta["h"]], src[meta["m"]])
        return (t - meta.get("origin", 18.0)) % 24.0
    if kind == "weekly_mean":
        a, b = meta["parts"]
        return (5 * src[a] + 2 * src[b]) / 7.0
    raise ValueError(f"unknown derived kind: {kind}")


def audit_pooled(frames: dict[str, pd.DataFrame], cfg: dict) -> dict:
    """Pool years within one 기수 using the guide's PSU-ratio rule (§2-1, p.30):
    w_pool = w_year * (PSUs in that year / total PSUs over the pooled years)."""
    pool, design, wmap = cfg["pooling"], cfg["design"], cfg["weights"]
    psu = design["psu"]
    psu_counts = {y: int(f[psu].nunique()) for y, f in frames.items()}
    total = sum(psu_counts.values())
    wcols = {resolve_weight(cfg["domains"][d], wmap, "pooled") for d in pool["domains"]}
    parts = []
    for y, f in frames.items():
        f = f.copy()
        ratio = psu_counts[y] / total
        for wc in wcols:
            if wc in f:
                f[wc] = pd.to_numeric(f[wc], errors="coerce") * ratio
        parts.append(f)
    combined = pd.concat(parts, ignore_index=True)
    res = audit_year(combined, "pooled", cfg, domains=pool["domains"])
    res["pooling"] = {"method": pool["method"], "years": list(frames),
                      "psu_counts": psu_counts, "psu_total": total,
                      "ratios": {y: psu_counts[y] / total for y in frames},
                      "weights_scaled": sorted(wcols)}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-data-in-repo", action="store_true", help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)

    if not a.allow_data_in_repo:
        assert_outside_repo(a.data_dir)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    report = {
        "script": "fitgraph_knhanes_audit.py", "version": SCRIPT_VERSION,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "disclosure": cfg["disclosure"], "pooling": cfg["pooling"],
        "note": "Aggregates only. Per-year estimates, plus pooled estimates for pooling.domains when every pooling year is given.",
        "inputs": {}, "years": {},
    }
    pool = cfg.get("pooling", {})
    pool_years = pool.get("years", [])
    do_pool = bool(pool.get("enabled")) and all(y in a.years for y in pool_years) and len(pool_years) > 1
    pool_frames: dict[str, pd.DataFrame] = {}
    for y in a.years:
        path = find_file(a.data_dir, cfg["files"][y])
        report["inputs"][y] = {"file_name": path.name, "size_bytes": path.stat().st_size,
                               "sha256": sha256(path),
                               "modified": _dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")}
        df = read_table(path)
        report["years"][y] = audit_year(df, y, cfg)
        if do_pool and y in pool_years:
            keep = wanted_columns(cfg, "pooled")
            df = normalize_columns(df, keep)
            pool_frames[y] = df[[c for c in keep if c in df.columns]].copy()
        del df
    if do_pool:
        report["pooled"] = audit_pooled(pool_frames, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote aggregate report for {len(a.years)} year(s) to {a.out}")
    print("Review it before sharing. It contains aggregates only, by design.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
