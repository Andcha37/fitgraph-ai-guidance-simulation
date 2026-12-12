"""FitGraph research — FG-P2-003-1 Workstream B: caffeine content table v2, day-level
caffeine aggregates and distribution fitting (KNHANES 24RC). Aggregate output only.

Three parts
  build    (no raw data) Screens every food name in the three 영양조사 코드자료집 for caffeine
           sources and writes local/caffeine_content_v2.csv (schema below) plus
           local/caffeine_name_screen_v2.csv (codes screened out by name = assumed 0, flagged).
  run      (researcher, local raw data) Day-level caffeine by year x ID, person status, coverage,
           code frequency, time-of-day events, candidate distribution fits with a 2022->2023
           selection and a 2022-23 -> 2024 holdout evaluation. Writes one aggregate JSON.
  generate (no raw data) caffeine_day(): a day-level draw (status -> total -> events) from the
           aggregate parameters.

Content v2 schema: year, code, name, preparation, quantity_unit, source_id, source_url, source_date,
caffeine_mg_per_100g, low, high, match_type, density, serving_size, conversion_basis, confidence,
reviewer_note. match_type in {exact_domestic, domestic_category, foreign_category, zero_verified,
unknown}. low/high stay null without evidence. mg/100 mL values are not converted without a density.

Record status in the pipeline
  content          code in the v2 table with a value (foreign/domestic/exact/zero_verified)
  unknown          code in the v2 table without a value (never 0)
  name_screened    code in the codebook whose name has no caffeine-source keyword: assumed 0
                   (assumption CAF_NAME_SCREEN, reported with its share)
  not_in_codebook  code absent from that year's codebook: unknown
  amount_missing   NF_INTK missing or negative: unknown (never 0)
Person-day status: confirmed_zero (C_known=0, no unknown), positive_estimated (C_known>0, no unknown),
indeterminate_zero (C_known=0 with unknown), incomplete_positive (C_known>0 with unknown).
C_known is the partial estimate under the current mapping; it is not a lower bound.
One 24-h recall describes one day; it does not identify habitual intake.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_caffeine_content as b1  # noqa: E402

CAF2_VERSION = "0.2.0"
YEARS = ["2022", "2023", "2024"]
AGE10 = [(18, 29), (30, 39), (40, 49), (50, 64)]
TIME_BINS = [(0, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 21), (21, 24)]
MATCH_TYPES = {"exact_domestic", "domestic_category", "foreign_category", "zero_verified", "unknown"}
V2_COLS = ["year", "code", "name", "preparation", "quantity_unit", "source_id", "source_url", "source_date",
           "caffeine_mg_per_100g", "low", "high", "match_type", "density", "serving_size", "conversion_basis",
           "confidence", "reviewer_note"]
SUP = "<30"
FDC_URL = "https://fdc.nal.usda.gov/ (SR Legacy April 2018, CC0)"

# Broad screen for possible caffeine sources (coffee, tea leaves, cola, guarana, cocoa/chocolate, energy drinks).
CANDIDATE = (r"커피|카페|라떼|라테|아메리카노|에스프레소|모카|카푸치노|마끼아또|프라푸치노|콜드브루|더치|녹차|홍차|말차|"
             r"보이차|우롱|자스민|얼그레이|밀크티|아이스티|차$|차,|차\(|티백|마테|과라나|구아라나|콜라|펩시|코카|에너지|"
             r"핫식스|레드불|몬스터|박카스|마운틴듀|초콜릿|초콜렛|초코|코코아|카카오|브라우니|티라미수|오레오|카페인|각성")

# v2 additions (reviewed by name; researcher review pending). Zero rules: tea-leaf-free infusions.
EXTRA_ZERO = [(r"도라지차|보리차|야콘차|대추차|둥굴레차|카모마일차|뽕잎차|모과차|옥수수수염차|헛개차", None, 0.0,
               "grain/herbal infusion without tea leaves; caffeine-free by composition")]
# Checked before the v1 rules (v1 maps "사이다" to zero, which would catch 사이다,마운틴듀).
EXTRA_BEFORE = [(r"마운틴듀", 174828, None, "Mountain Dew approximated by yellow-green citrus soft drink with caffeine")]
EXTRA_AFTER = [
    (r"아이스티", 175089, None, "iced-tea mix powder approximated by sweetened instant tea powder"),
    (r"초코.*우유|우유.*초코|초코렛우유|네스퀵초코", 170879, None, "chocolate milk"),
    (r"스니커즈", 169589, None, "SNICKERS bar"),
    (r"트윅스", 168768, None, "TWIX caramel cookie bar"),
    (r"초코바|핫브레이크|자유시간|크런키", 169589, None, "chocolate-coated candy bar approximated by SNICKERS"),
    (r"초코파이|몽쉘|오예스|빅파이|찰떡파이|오뜨|초코롤", 174942, None, "chocolate snack cake (creme-filled)"),
    (r"초코칩|초코하임|초코픽|다이제\(초코\)|포키 초코|초코비|미쯔|초코송이|콘초코|초코볼|초코웨하스", 172719, None,
     "chocolate-coated or chocolate cookie approximated by chocolate-coated sandwich cookie"),
    (r"오레오", 172718, None, "chocolate sandwich cookie"),
    (r"뉴텔라", 168000, None, "chocolate-flavored hazelnut spread"),
    (r"시리얼.*초코|첵스", 172973, None, "chocolate-flavored cereal"),
    (r"아이스크림.*초코|아이스밀크.*초코|초코퍼지|하겐다즈 초코", 168809, None, "chocolate ice cream"),
    (r"요구르트.*초코", 172208, None, "chocolate yogurt"),
]
BEAN_CODE = "15100"  # 커피, 원두: recorded unit unresolved (beverage vs grounds) -> scenarios


# ------------------------------------------------------------------ build (no raw data)
def read_codebook(xlsx: Path, sheet: int = 2) -> pd.DataFrame:
    z = zipfile.ZipFile(xlsx)
    ss = [html.unescape("".join(re.findall(r"<t[^>]*>([^<]*)</t>", si)))
          for si in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), re.S)]
    x = z.read(f"xl/worksheets/sheet{sheet}.xml").decode("utf-8")
    rows = []
    for r in re.findall(r"<row[^>]*>(.*?)</row>", x, re.S):
        rows.append({ref: (ss[int(v)] if 't="s"' in t else v)
                     for ref, t, v in re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(?:<f>.*?</f>)?<v>([^<]*)</v>', r)})
    d = pd.DataFrame(rows[1:]).rename(columns={"A": "code", "B": "name"})[["code", "name"]]
    d["code"] = d["code"].astype(str).str.zfill(5)
    return d


def classify(name: str, fdc: pd.DataFrame) -> dict:
    for pat, fid, val, note in EXTRA_BEFORE + EXTRA_ZERO + b1.RULES + EXTRA_AFTER:
        if re.search(pat, name):
            if fid is None:
                if val != 0:
                    raise ValueError("composition rules must be zero")
                return {"caffeine_mg_per_100g": 0.0, "match_type": "zero_verified", "source_id": "composition",
                        "source_url": "", "confidence": "medium (composition, name-level review)", "reviewer_note": note}
            return {"caffeine_mg_per_100g": float(fdc.loc[fid, "amount"]), "match_type": "foreign_category",
                    "source_id": f"USDA FDC SR Legacy {fid}: {fdc.loc[fid, 'description']}", "source_url": FDC_URL,
                    "confidence": "low (foreign similar food)", "reviewer_note": note + "; rule-mapped by name, researcher review pending"}
    return {"caffeine_mg_per_100g": np.nan, "match_type": "unknown", "source_id": "", "source_url": "",
            "confidence": "", "reviewer_note": "caffeine source possible; content not established"}


def build_v2(codebooks: dict[str, pd.DataFrame], fdc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, screened = [], []
    for y, cb in codebooks.items():
        for r in cb.itertuples():
            name = str(r.name)
            if not re.search(CANDIDATE, name):
                screened.append({"year": y, "code": r.code, "name": name})
                continue
            c = classify(name, fdc)
            row = {k: None for k in V2_COLS}
            row.update(year=y, code=r.code, name=name, preparation="as recorded in 24RC", quantity_unit="g (NF_INTK)",
                       source_date="2018-04" if c["match_type"] == "foreign_category" else None,
                       conversion_basis="per 100 g; no mL conversion", **c)
            if r.code == BEAN_CODE:
                row["reviewer_note"] = ("UNIT UNRESOLVED: beverage vs grounds not confirmed in the codebook. Scenario BREWED uses "
                                        "brewed coffee; scenario UNIT_UNKNOWN treats the record as unknown")
            rows.append(row)
    return pd.DataFrame(rows, columns=V2_COLS), pd.DataFrame(screened)


def validate_v2(t: pd.DataFrame) -> list[str]:
    err = []
    missing = [c for c in V2_COLS if c not in t.columns]
    if missing:
        return [f"missing columns {missing}"]
    if t.duplicated(["year", "code"]).any():
        err.append("duplicate year x code")
    bad = set(t.match_type) - MATCH_TYPES
    if bad:
        err.append(f"invalid match_type {bad}")
    v = pd.to_numeric(t.caffeine_mg_per_100g, errors="coerce")
    if (v < 0).any():
        err.append("negative content")
    if ((t.match_type == "unknown") & v.notna()).any():
        err.append("unknown rows must have no value")
    if ((t.match_type != "unknown") & v.isna()).any():
        err.append("non-unknown rows need a value")
    if ((t.match_type == "zero_verified") & (v != 0)).any():
        err.append("zero_verified rows must be 0")
    lo, hi = pd.to_numeric(t.low, errors="coerce"), pd.to_numeric(t.high, errors="coerce")
    if ((lo.notna() & (lo > v)) | (hi.notna() & (hi < v)) | (lo.notna() & hi.notna() & (lo > hi))).any():
        err.append("low <= value <= high violated")
    ml = t.quantity_unit.astype(str).str.contains("mL", case=False) & pd.to_numeric(t.density, errors="coerce").isna()
    if ml.any():
        err.append("mL-based content without density")
    return err


# ------------------------------------------------------------------ record and person-day level
def parse_hhmm(t: pd.Series) -> pd.DataFrame:
    num = pd.to_numeric(t, errors="coerce")
    special = num.isin([8881, 8882, 8883])
    hh, mm = num // 100, num % 100
    valid = num.notna() & ~special & hh.between(0, 23) & mm.between(0, 59)
    return pd.DataFrame({"hour": hh.where(valid), "time_status": np.where(valid, "valid", np.where(special, "special_unknown",
                                                                                                    np.where(num.isna(), "missing", "invalid")))},
                        index=t.index)


def record_content(rc: pd.DataFrame, content: pd.DataFrame, screened: pd.DataFrame, scenario: str = "BREWED") -> pd.DataFrame:
    """rc needs year, ID, N_FCODE, NF_INTK, N_MEAL_T. Returns one row per record with mg and status."""
    r = rc.copy()
    r["year"] = r["year"].astype(str)
    r["code"] = r["N_FCODE"].astype(str).str.strip().str.zfill(5)
    r["NF_INTK"] = pd.to_numeric(r["NF_INTK"], errors="coerce")
    c = content.copy()
    c["year"], c["code"] = c["year"].astype(str), c["code"].astype(str).str.zfill(5)
    c["val"] = pd.to_numeric(c["caffeine_mg_per_100g"], errors="coerce")
    if scenario == "UNIT_UNKNOWN":
        c.loc[c.code == BEAN_CODE, ["val", "match_type"]] = [np.nan, "unknown"]
    elif scenario != "BREWED":
        raise ValueError(scenario)
    r = r.merge(c[["year", "code", "val", "match_type"]], on=["year", "code"], how="left")
    s = screened.assign(year=screened["year"].astype(str), code=screened["code"].astype(str).str.zfill(5))[["year", "code"]]
    s["screen"] = True
    r = r.merge(s, on=["year", "code"], how="left")
    st = np.where(r.match_type.notna(), np.where(r.match_type == "unknown", "unknown", "content"),
                  np.where(r.screen.fillna(False).astype(bool), "name_screened", "not_in_codebook"))
    st = np.where((st == "content") & (r.NF_INTK.isna() | (r.NF_INTK < 0)), "amount_missing", st)
    r["status"] = st
    r["mg"] = np.where(st == "content", r.NF_INTK * r.val / 100.0, 0.0)
    r["candidate"] = r.match_type.notna()
    t = parse_hhmm(r.get("N_MEAL_T", pd.Series(index=r.index, dtype=float)))
    r["hour"], r["time_status"] = t["hour"], t["time_status"]
    return r


def person_day(rec: pd.DataFrame) -> pd.DataFrame:
    rec = rec.assign(unk=rec.status.isin(["unknown", "not_in_codebook", "amount_missing"]))
    g = rec.groupby(["year", "ID"])
    out = pd.DataFrame({"c_known": g["mg"].sum(), "n_unknown": g["unk"].sum(), "n_records": g.size()})
    pos = rec[rec.mg > 0]
    if len(pos):
        ev = pos.assign(ev=np.where(pos.hour.notna(), pos.N_MEAL_T.astype(str), "unknown_" + pos.N_MEAL_T.astype(str)))
        e = ev.groupby(["year", "ID", "ev"]).agg(mg=("mg", "sum"), hour=("hour", "first")).reset_index()
        out["n_events"] = e.groupby(["year", "ID"]).size()
        out["first_hour"] = e.groupby(["year", "ID"]).hour.min()
        out["last_hour"] = e.groupby(["year", "ID"]).hour.max()
        out.attrs["events"] = e
    else:
        out["n_events"], out["first_hour"], out["last_hour"] = np.nan, np.nan, np.nan
        out.attrs["events"] = pd.DataFrame(columns=["year", "ID", "ev", "mg", "hour"])
    out["n_events"] = out["n_events"].fillna(0)
    out["status"] = np.select([(out.c_known == 0) & (out.n_unknown == 0), (out.c_known > 0) & (out.n_unknown == 0),
                               (out.c_known == 0) & (out.n_unknown > 0)],
                              ["confirmed_zero", "positive_estimated", "indeterminate_zero"], "incomplete_positive")
    return out


# ------------------------------------------------------------------ weighted statistics and distributions
def wq(y, w, qs):
    y, w = np.asarray(y, float), np.asarray(w, float)
    o = np.argsort(y)
    y, w = y[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, y)


def _digamma(x):
    r = 0.0
    while x < 6:
        r -= 1 / x
        x += 1
    f = 1 / (x * x)
    return r + math.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))


def _trigamma(x):
    r = 0.0
    while x < 6:
        r += 1 / (x * x)
        x += 1
    f = 1 / (x * x)
    return r + 1 / x + f / 2 + (1 / x ** 3) * (1 / 6 - f * (1 / 30 - f * (1 / 42 - f / 30)))


def fit_gamma(y, w) -> dict:
    y, w = np.asarray(y, float), np.asarray(w, float)
    m = np.average(y, weights=w)
    s = math.log(m) - np.average(np.log(y), weights=w)
    k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    for _ in range(100):
        step = (math.log(k) - _digamma(k) - s) / (1 / k - _trigamma(k))
        k = max(k - step, 1e-6)
        if abs(step) < 1e-12:
            break
    return {"shape": k, "scale": m / k}


def gamma_cdf(x, k, theta):
    """Regularized lower incomplete gamma P(k, x/theta) (series / continued fraction)."""
    out = []
    lg = math.lgamma(k)
    for xi in np.atleast_1d(x):
        z = xi / theta
        if z <= 0:
            out.append(0.0)
            continue
        if z < k + 1:
            ap, s, d = k, 1 / k, 1 / k
            for _ in range(1000):
                ap += 1
                d *= z / ap
                s += d
                if abs(d) < abs(s) * 1e-14:
                    break
            out.append(s * math.exp(-z + k * math.log(z) - lg))
        else:
            b, c, d = z + 1 - k, 1 / 1e-300, 1 / (z + 1 - k)
            h = d
            for i in range(1, 1000):
                an = -i * (i - k)
                b += 2
                d = an * d + b
                d = 1e-300 if abs(d) < 1e-300 else d
                c = b + an / c
                c = 1e-300 if abs(c) < 1e-300 else c
                d = 1 / d
                h *= d * c
                if abs(d * c - 1) < 1e-14:
                    break
            out.append(1 - math.exp(-z + k * math.log(z) - lg) * h)
    return np.array(out)


def _ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2)))


EMP_Q = np.round(np.arange(0.01, 1.0, 0.01), 2)


def fit_family(fam: str, y, w) -> dict:
    y, w = np.asarray(y, float), np.asarray(w, float)
    if fam == "lognormal":
        ly = np.log(y)
        mu = float(np.average(ly, weights=w))
        return {"family": fam, "mu": mu, "sigma": float(math.sqrt(np.average((ly - mu) ** 2, weights=w)))}
    if fam == "gamma":
        return {"family": fam, **fit_gamma(y, w)}
    if fam == "empirical":
        return {"family": fam, "q": EMP_Q.tolist(), "x": wq(y, w, EMP_Q).tolist(),
                "tails": "below p01 / above p99: linear in log x vs normal score using the edge slope (ASSUMPTION)"}
    raise ValueError(fam)


def cdf(m: dict, x) -> np.ndarray:
    x = np.asarray(x, float)
    if m["family"] == "lognormal":
        return _ncdf((np.log(x) - m["mu"]) / m["sigma"])
    if m["family"] == "gamma":
        return gamma_cdf(x, m["shape"], m["scale"])
    q, xs = np.array(m["q"]), np.array(m["x"])
    return np.interp(x, xs, q, left=0.0, right=1.0)


def quantile(m: dict, p) -> np.ndarray:
    p = np.atleast_1d(np.asarray(p, float))
    if m["family"] == "lognormal":
        from statistics import NormalDist
        return np.array([math.exp(m["mu"] + m["sigma"] * NormalDist().inv_cdf(pi)) for pi in p])
    if m["family"] == "gamma":
        out = []
        for pi in p:
            lo, hi = 0.0, m["shape"] * m["scale"] * 50
            for _ in range(200):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if gamma_cdf([mid], m["shape"], m["scale"])[0] < pi else (lo, mid)
            out.append((lo + hi) / 2)
        return np.array(out)
    return sample_empirical(m, p)


def sample_empirical(m: dict, u: np.ndarray) -> np.ndarray:
    from statistics import NormalDist
    nd = NormalDist()
    q, lx = np.array(m["q"]), np.log(np.array(m["x"]))
    z = np.array([nd.inv_cdf(v) for v in q])
    zu = np.array([nd.inv_cdf(min(max(v, 1e-12), 1 - 1e-12)) for v in np.atleast_1d(u)])
    s_lo = max((lx[1] - lx[0]) / (z[1] - z[0]), 1e-6)
    s_hi = max((lx[-1] - lx[-2]) / (z[-1] - z[-2]), 1e-6)
    out = np.interp(zu, z, lx)
    out = np.where(zu < z[0], lx[0] + s_lo * (zu - z[0]), out)
    out = np.where(zu > z[-1], lx[-1] + s_hi * (zu - z[-1]), out)
    return np.exp(out)


def weighted_ks(m: dict, y, w) -> float:
    y, w = np.asarray(y, float), np.asarray(w, float)
    o = np.argsort(y)
    y, w = y[o], w[o]
    ecdf_hi = np.cumsum(w) / w.sum()
    ecdf_lo = ecdf_hi - w / w.sum()
    F = cdf(m, y)
    return float(max(np.max(np.abs(F - ecdf_hi)), np.max(np.abs(F - ecdf_lo))))


# ------------------------------------------------------------------ generator (no raw data)
def caffeine_day(cp: dict, sex: int, age: int, rng: np.random.Generator, rng_time: np.random.Generator | None = None) -> dict:
    """One day: P(consumer | sex, age10) -> total from the selected family (by sex) -> events.

    R6-C F2: 'time_unknown' is an observation category of the recall (time not recorded), not a latent behaviour. With
    rng_time given, an event that drew 'time_unknown' is redrawn from the valid bins with P*(h) = P(h) / (1 - P(unknown))
    and uniform within the bin, from the separate stream rng_time only. The main stream is consumed exactly as before, so
    every other draw (consumer, total, count, the other events' bins and hours, the next persons) is unchanged.
    Assumption: whether the time was recorded is independent of the actual time (missing at random over bins).
    No valid bin mass -> the event keeps hour None and the reason 'caffeine_valid_hour_mass_zero' (a recorded failure).
    rng_time None = the earlier behaviour (hour None kept)."""
    band = next(f"{lo}-{hi}" for lo, hi in AGE10 if lo <= age <= hi)
    p = cp["p_consumer"][f"{sex}|{band}"]
    if not isinstance(p, (int, float)):
        return {"caf_status": "unknown", "caf_total_mg": np.nan, "caf_events": None, "caf_missing_reason": "suppressed cell"}
    if rng.random() >= p:
        return {"caf_status": "zero", "caf_total_mg": 0.0, "caf_events": [], "caf_missing_reason": None}
    m = cp["amount_model"][str(sex)]
    u = rng.random()
    if m["family"] == "lognormal":
        from statistics import NormalDist
        tot = math.exp(m["mu"] + m["sigma"] * NormalDist().inv_cdf(u))
    elif m["family"] == "gamma":
        tot = float(rng.gamma(m["shape"], m["scale"]))
    else:
        tot = float(sample_empirical(m, np.array([u]))[0])
    ev = cp["events"]
    ks = list(ev["n_events_p"])
    k = ks[rng.choice(len(ks), p=np.array([ev["n_events_p"][x] for x in ks]) / sum(ev["n_events_p"].values()))]
    k = int(k.rstrip("+"))
    shares = np.array(ev["mean_ordered_share"].get(str(k), [1.0 / k] * k), float)
    shares = shares / shares.sum()
    bins = list(ev["event_hour_bin_p"])
    bp = np.array([ev["event_hour_bin_p"][b] for b in bins], float)
    hours, reason = [], None
    valid = [i for i, b in enumerate(bins) if b != "time_unknown"]
    pv = bp[valid]
    for _ in range(k):
        b = bins[rng.choice(len(bins), p=bp / bp.sum())]
        if b == "time_unknown":
            if rng_time is None:
                hours.append(None)
            elif pv.sum() <= 0:
                hours.append(None)
                reason = "caffeine_valid_hour_mass_zero"
            else:
                bv_ = bins[valid[rng_time.choice(len(valid), p=pv / pv.sum())]]
                lo, hi = map(int, bv_.split("-"))
                hours.append(float(rng_time.uniform(lo, hi)))
        else:
            lo, hi = map(int, b.split("-"))
            hours.append(float(rng.uniform(lo, hi)))
    known = sorted(h for h in hours if h is not None)
    hours = known + [None] * (len(hours) - len(known))
    events = [{"hour": h, "mg": float(tot * s)} for h, s in zip(hours, shares)]
    return {"caf_status": "positive", "caf_total_mg": float(tot), "caf_events": events, "caf_missing_reason": reason}


# ------------------------------------------------------------------ run (researcher, local)
def _p(n, x):
    return x if n >= 30 else SUP


def run(person: pd.DataFrame, rc: pd.DataFrame, content, screened: pd.DataFrame,
        min_cell: int = 30, seed: int = 20261129) -> dict:
    """person: year, ID, age, sex, BE5_1, wt_tot, HE_wt, psu. rc: year, ID, N_FCODE, NF_INTK, N_MEAL_T."""
    person = person.copy()
    person["year"] = person["year"].astype(str)
    pop = person[person.age.between(18, 64) & person.sex.isin([1, 2]) & person.BE5_1.isin([2, 3, 4, 5, 6]) & (person.wt_tot > 0)]
    tables = content if isinstance(content, dict) else {"": content}
    res: dict = {"version": CAF2_VERSION, "content_tables": {k or "default": {"rows": int(len(v)), "by_match_type": v.match_type.value_counts().to_dict()}
                                                             for k, v in tables.items()}, "scenarios": {}}
    for label, tab in tables.items():
        for scen in ("BREWED", "UNIT_UNKNOWN"):
            key = f"{label}_{scen}" if label else scen
            rec = record_content(rc, tab, screened, scen)
            rec = rec.merge(pop[["year", "ID", "wt_tot"]], on=["year", "ID"], how="inner")
            pdy = person_day(rec)
            D = pop.merge(pdy, left_on=["year", "ID"], right_index=True, how="inner")
            res["scenarios"][key] = scenario_summary(D, rec, pdy.attrs["events"], min_cell, seed, scen == "BREWED")
            res["scenarios"][key]["by_match_type"] = match_type_contribution(rec)
    res["population_with_recall"] = {y: int((pop.year == y).sum()) for y in YEARS}
    res["note"] = ("Single-day 24-h recall; C_known = partial estimate under the current content mapping; "
                   "name_screened records are assumed 0 (CAF_NAME_SCREEN). Dietary caffeine only: supplements and "
                   "medicines are not captured.")
    return res


def match_type_contribution(rec: pd.DataFrame) -> dict:
    """Weighted share of candidate records and of caffeine (mg) by match_type (person weights)."""
    c = rec[rec.candidate]
    w = c["wt_tot"] if "wt_tot" in c else pd.Series(1.0, index=c.index)
    out = {}
    tot_w, tot_mg = float(w.sum()), float((c.mg * w).sum())
    for mt, g in c.groupby("match_type"):
        ww = w.loc[g.index]
        out[mt] = {"weighted_record_share": float(ww.sum() / tot_w) if tot_w else None,
                   "caffeine_share": float((g.mg * ww).sum() / tot_mg) if tot_mg else None}
    return out


def coverage(rec: pd.DataFrame) -> dict:
    cand = rec[rec.candidate]
    ok = cand.status.eq("content")
    return {"records_total": int(len(rec)),
            "status_share_records": rec.status.value_counts(normalize=True).round(4).to_dict(),
            "candidate_records": int(len(cand)), "candidate_records_with_content_or_zero": float(ok.mean()) if len(cand) else None,
            "candidate_grams_with_content_or_zero": float(cand.loc[ok, "NF_INTK"].sum() / cand.NF_INTK.sum()) if len(cand) else None,
            "target_95pct_met": bool(len(cand) and ok.mean() >= 0.95),
            "invalid_time_records": int((rec.time_status == "invalid").sum()),
            "amount_missing_records": int((rec.status == "amount_missing").sum())}


def code_frequency(rec: pd.DataFrame, min_cell: int) -> list:
    out = []
    sub = rec[rec.status.isin(["unknown", "not_in_codebook"]) | (rec.candidate & (rec.mg > 0))]
    for (y, code, st), g in sub.groupby(["year", "code", "status"]):
        npers = g.ID.nunique()
        out.append({"year": y, "code": code, "status": st, "n_persons": _p(npers, int(npers)),
                    "grams_total_share_of_status": _p(npers, float(g.NF_INTK.sum() / max(sub[sub.status == st].NF_INTK.sum(), 1e-9))),
                    "record_g_p50": _p(npers, float(np.nanmedian(g.NF_INTK)))})
    return sorted(out, key=lambda r: (r["status"], -(r["n_persons"] if isinstance(r["n_persons"], int) else 0)))


def scenario_summary(D: pd.DataFrame, rec: pd.DataFrame, events: pd.DataFrame, min_cell: int, seed: int, full: bool) -> dict:
    out = {"coverage": coverage(rec), "status_by_year": {}}
    for y in YEARS:
        d = D[D.year == y]
        if len(d) >= min_cell:
            w = d.wt_tot
            out["status_by_year"][y] = {"n": int(len(d)), **{s: float(w[d.status == s].sum() / w.sum())
                                                                 for s in ("confirmed_zero", "positive_estimated", "indeterminate_zero", "incomplete_positive")}}
    definite = D.status.isin(["confirmed_zero", "positive_estimated"])
    out["complete_case_bias"] = {"definite_share_weighted": float(D.wt_tot[definite].sum() / D.wt_tot.sum())}
    for var in ("age", "HE_wt"):
        out["complete_case_bias"][f"mean_{var}_definite"] = float(np.average(D.loc[definite, var].dropna(), weights=D.loc[definite & D[var].notna(), "wt_tot"]))
        out["complete_case_bias"][f"mean_{var}_all"] = float(np.average(D[var].dropna(), weights=D.loc[D[var].notna(), "wt_tot"]))
    if not full:
        out["descriptive_2022_2024"] = describe(D, definite, min_cell)
        return out
    out["code_frequency"] = code_frequency(rec, min_cell)
    out["descriptive_2022_2024"] = describe(D, definite, min_cell)
    out["events"] = event_summary(D, events, min_cell)
    out["selection"], out["holdout"], out["params"] = select_and_holdout(D, min_cell, seed)
    if isinstance(out["params"], dict):
        out["params"]["events"] = out["events"]["for_generator"]
    return out


def describe(D, definite, min_cell) -> dict:
    out = {}
    w = D.wt_tot
    out["consumer_share_definite"] = float(w[definite & (D.c_known > 0)].sum() / w[definite].sum())
    out["consumer_share_range"] = {"low_all_indeterminate_zero": float(w[D.c_known > 0].sum() / w.sum()),
                                   "high_all_indeterminate_positive": float(w[(D.c_known > 0) | (D.status == "indeterminate_zero")].sum() / w.sum())}
    pos = D[(D.c_known > 0) & definite]
    if len(pos) >= min_cell:
        out["positive_mg"] = {f"p{int(q * 100):02d}": float(v) for q, v in zip([.05, .1, .25, .5, .75, .9, .95, .99], wq(pos.c_known, pos.wt_tot, [.05, .1, .25, .5, .75, .9, .95, .99]))}
        out["positive_mg"]["mean"] = float(np.average(pos.c_known, weights=pos.wt_tot))
        pk = pos[pos.HE_wt > 0]
        out["positive_mg_per_kg_p50"] = float(wq(pk.c_known / pk.HE_wt, pk.wt_tot, [.5])[0])
    out["mean_mg_all_definite"] = float(np.average(D.loc[definite, "c_known"], weights=D.loc[definite, "wt_tot"]))
    out["by_sex_age"] = {}
    for s in (1, 2):
        for lo, hi in AGE10:
            m = definite & (D.sex == s) & D.age.between(lo, hi)
            n = int(m.sum())
            if n < min_cell:
                out["by_sex_age"][f"{s}|{lo}-{hi}"] = {"n": SUP}
                continue
            cell = {"n": n, "p_consumer": float(w[m & (D.c_known > 0)].sum() / w[m].sum())}
            pm = m & (D.c_known > 0)
            if int(pm.sum()) >= min_cell:
                cell["positive_p50"] = float(wq(D.loc[pm, "c_known"], w[pm], [.5])[0])
            out["by_sex_age"][f"{s}|{lo}-{hi}"] = cell
    return out


def event_summary(D, ev, min_cell) -> dict:
    keep = D[D.status.isin(["positive_estimated", "incomplete_positive"])][["year", "ID", "wt_tot", "n_events", "first_hour", "last_hour"]]
    out = {}
    if len(keep) < min_cell:
        return {"status": SUP}
    w = keep.wt_tot
    kcat = keep.n_events.clip(upper=4).astype(int).astype(str).replace("4", "4+")
    out["n_events_p"] = {k: float(w[kcat == k].sum() / w.sum()) for k in ["1", "2", "3", "4+"]}
    e = ev.merge(keep[["year", "ID", "wt_tot"]], on=["year", "ID"])
    lab = pd.Series("time_unknown", index=e.index)
    for lo, hi in TIME_BINS:
        lab[e.hour.between(lo, hi - 1e-9)] = f"{lo:02d}-{hi:02d}"
    out["event_hour_bin_p"] = {b: float(e.wt_tot[lab == b].sum() / e.wt_tot.sum()) for b in [f"{lo:02d}-{hi:02d}" for lo, hi in TIME_BINS] + ["time_unknown"]}
    out["mg_by_hour_bin_share"] = {b: float((e.mg * e.wt_tot)[lab == b].sum() / (e.mg * e.wt_tot).sum()) for b in out["event_hour_bin_p"]}
    shares = {}
    e = e.sort_values(["year", "ID", "hour"])
    e["tot"] = e.groupby(["year", "ID"]).mg.transform("sum")
    e["k"] = e.groupby(["year", "ID"]).mg.transform("size")
    e["rank"] = e.groupby(["year", "ID"]).cumcount()
    for k in (1, 2, 3):
        sub = e[e.k == k]
        if sub.groupby(["year", "ID"]).ngroups >= min_cell:
            shares[str(k)] = [float(np.average(sub.loc[sub["rank"] == r, "mg"] / sub.loc[sub["rank"] == r, "tot"], weights=sub.loc[sub["rank"] == r, "wt_tot"])) for r in range(k)]
    out["mean_ordered_share"] = shares
    for c in ("first_hour", "last_hour"):
        kk = keep[keep[c].notna()]
        if len(kk) >= min_cell:
            out[c] = {f"{lo:02d}-{hi:02d}": float(kk.wt_tot[kk[c].between(lo, hi - 1e-9)].sum() / kk.wt_tot.sum()) for lo, hi in TIME_BINS}
    out["for_generator"] = {"n_events_p": out["n_events_p"], "event_hour_bin_p": out["event_hour_bin_p"], "mean_ordered_share": shares,
                            "assumptions": "event hours drawn independently from the pooled event-hour distribution and sorted; "
                                           "amounts split by the mean ordered share for that event count (4+ events use 4 equal shares)"}
    return out


def _cell_probs(d, min_cell):
    out = {}
    for s in (1, 2):
        for lo, hi in AGE10:
            m = (d.sex == s) & d.age.between(lo, hi)
            out[f"{s}|{lo}-{hi}"] = float(d.wt_tot[m & (d.c_known > 0)].sum() / d.wt_tot[m].sum()) if int(m.sum()) >= min_cell else SUP
    return out


def _simulate(probs, models_by_sex, comp, n, rng):
    """Weighted composition comp {cell: share}. Returns (share consumers, mean all, consumer quantiles)."""
    cells = list(comp)
    pc = np.array([comp[c] for c in cells])
    pick = rng.choice(len(cells), size=n, p=pc / pc.sum())
    vals = np.zeros(n)
    cons = np.zeros(n, bool)
    for i, c in enumerate(cells):
        m = pick == i
        p = probs[c] if isinstance(probs[c], float) else np.nan
        cm = m & (rng.random(n) < p)
        cons |= cm
        mod = models_by_sex[c.split("|")[0]]
        u = rng.random(int(cm.sum()))
        if mod["family"] == "lognormal":
            from statistics import NormalDist
            nd = NormalDist()
            vals[cm] = np.exp(mod["mu"] + mod["sigma"] * np.array([nd.inv_cdf(x) for x in u]))
        elif mod["family"] == "gamma":
            vals[cm] = rng.gamma(mod["shape"], mod["scale"], int(cm.sum()))
        else:
            vals[cm] = sample_empirical(mod, u)
    q = np.quantile(vals[cons], [.25, .5, .75, .9]) if cons.any() else np.full(4, np.nan)
    return float(cons.mean()), float(vals.mean()), q


def select_and_holdout(D, min_cell, seed):
    definite = D.status.isin(["confirmed_zero", "positive_estimated"])
    Dd = D[definite]
    fams = ("lognormal", "gamma", "empirical")
    sel = {}
    f22 = Dd[(Dd.year == "2022") & (Dd.c_known > 0)]
    e23 = Dd[(Dd.year == "2023") & (Dd.c_known > 0)]
    if min(len(f22), len(e23)) < min_cell:
        return {"status": "NOT_EVALUATED"}, {"status": "NOT_EVALUATED"}, None
    for fam in fams:
        m = fit_family(fam, f22.c_known, f22.wt_tot)
        qe = wq(e23.c_known, e23.wt_tot, [.25, .5, .75, .9])
        qm = quantile(m, [.25, .5, .75, .9])
        sel[fam] = {"ks_2023": weighted_ks(m, e23.c_known, e23.wt_tot), "quantile_rel_err_2023": (np.abs(qm - qe) / qe).round(4).tolist()}
    best = min(fams, key=lambda f: sel[f]["ks_2023"])
    ties = [f for f in ("lognormal", "gamma") if sel[f]["ks_2023"] - sel[best]["ks_2023"] <= 0.005]
    chosen = ties[0] if ties else best
    sel["chosen"] = chosen
    sel["rule"] = "smallest weighted KS on 2023 (fit 2022); within 0.005 the simpler parametric family wins (lognormal before gamma)"
    # refit on 2022-23 with PSU-ratio pooled weights, evaluate on 2024
    fit = Dd[Dd.year.isin(["2022", "2023"])].copy()
    fit["wt_tot"] = fit["wt_tot"] / 2.0          # two years with equal PSU counts (192 each)
    ho = Dd[Dd.year == "2024"]
    probs = _cell_probs(fit, min_cell)
    models = {}
    for s in (1, 2):
        pos = fit[(fit.sex == s) & (fit.c_known > 0)]
        models[str(s)] = fit_family(chosen, pos.c_known, pos.wt_tot)
    comp = {}
    for s in (1, 2):
        for lo, hi in AGE10:
            m = (ho.sex == s) & ho.age.between(lo, hi)
            comp[f"{s}|{lo}-{hi}"] = float(ho.wt_tot[m].sum() / ho.wt_tot.sum())
    rng = np.random.default_rng(seed)
    sh, mean_all, q = _simulate(probs, models, comp, 400_000, rng)
    wo = ho.wt_tot
    obs_sh = float(wo[ho.c_known > 0].sum() / wo.sum())
    obs_mean = float(np.average(ho.c_known, weights=wo))
    hp = ho[ho.c_known > 0]
    obs_q = wq(hp.c_known, hp.wt_tot, [.25, .5, .75, .9])
    rel_q = np.abs(q - obs_q) / obs_q
    hold = {"n_holdout_definite": int(len(ho)), "consumer_share": {"model": sh, "observed": obs_sh, "abs_err_pp": abs(sh - obs_sh) * 100,
                                                                   "pass": abs(sh - obs_sh) <= 0.05},
            "mean_mg_all": {"model": mean_all, "observed": obs_mean, "rel_err": abs(mean_all - obs_mean) / obs_mean,
                            "pass": abs(mean_all - obs_mean) / obs_mean <= 0.15},
            "consumer_quantiles": {"model": q.tolist(), "observed": obs_q.tolist(), "rel_err": rel_q.round(4).tolist(),
                                   "pass": bool((rel_q <= 0.15).all())},
            "weighted_ks_2024_by_sex": {s: weighted_ks(models[s], hp[hp.sex == int(s)].c_known, hp[hp.sex == int(s)].wt_tot) for s in ("1", "2")},
            "note": "2024 kept for the final evaluation only; the content mapping used names from all three codebooks (stated limit)."}
    hold["verdict"] = "PASS" if all(hold[k]["pass"] for k in ("consumer_share", "mean_mg_all", "consumer_quantiles")) else "FAIL"
    params = {"source": "KNHANES 2022-2023 24RC, definite-status person-days, wt_tot", "p_consumer": probs, "amount_model": models,
              "family": chosen, "scenario": "BREWED"}
    return sel, hold, params


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--codebook-dir", type=Path, required=True)
    b.add_argument("--fdc-zip", type=Path, required=True)
    b.add_argument("--out", type=Path, default=Path("local/caffeine_content_v2.csv"))
    b.add_argument("--screen-out", type=Path, default=Path("local/caffeine_name_screen_v2.csv"))
    bb = sub.add_parser("build-v2b", help="domestic-evidence variants of the v2 table (FG-P2-003-2)")
    bb.add_argument("--v2", type=Path, default=Path("local/caffeine_content_v2.csv"))
    bb.add_argument("--outdir", type=Path, default=Path("local"))
    r = sub.add_parser("run")
    r.add_argument("--data-dir", type=Path, required=True)
    r.add_argument("--content", type=Path, default=Path("local/caffeine_content_v2.csv"))
    r.add_argument("--content-set", nargs="*", default=None, help="LABEL=path pairs; overrides --content (FG-P2-003-2)")
    r.add_argument("--screen", type=Path, default=Path("local/caffeine_name_screen_v2.csv"))
    r.add_argument("--out", type=Path, default=Path("results/v003_1/caffeine_validation_v2.json"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        files = {y: next(a.codebook_dir.glob(f"*({y})*코드자료집*.xlsx")) for y in YEARS}
        cbs = {y: read_codebook(f) for y, f in files.items()}
        t, s = build_v2(cbs, b1.load_fdc(a.fdc_zip))
        errs = validate_v2(t)
        if errs:
            raise SystemExit(f"content v2 invalid: {errs}")
        t.to_csv(a.out, index=False, encoding="utf-8-sig")
        s.to_csv(a.screen_out, index=False, encoding="utf-8-sig")
        print(t.groupby("year").match_type.value_counts().to_dict(), f"screened={len(s)} -> {a.out}, {a.screen_out}")
        return 0
    if a.cmd == "build-v2b":
        v2 = pd.read_csv(a.v2, dtype={"code": str, "year": str}, encoding="utf-8-sig")
        for lv in ("mid", "low", "high"):
            t = apply_domestic(v2, level=lv)
            f = a.outdir / f"caffeine_content_v2b_{lv}.csv"
            t.to_csv(f, index=False, encoding="utf-8-sig")
            print(lv, t.groupby("year").match_type.value_counts().to_dict(), "->", f)
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fitgraph_knhanes_audit as au
    import fitgraph_knhanes_caffeine as c1
    au.assert_outside_repo(a.data_dir)
    paths = dict(x.split("=", 1) for x in a.content_set) if a.content_set else {"": str(a.content)}
    content = {}
    for lab, pth in paths.items():
        t = pd.read_csv(pth, dtype={"code": str, "year": str}, encoding="utf-8-sig")
        errs = validate_v2(t)
        if errs:
            raise SystemExit(f"content {lab} invalid: {errs}")
        content[lab] = t
    if list(content) == [""]:
        content = content[""]
    screened = pd.read_csv(a.screen, dtype={"code": str, "year": str}, encoding="utf-8-sig")
    P, R = [], []
    for y in YEARS:
        yy = y[2:]
        p = au.normalize_columns(au.read_table(au.find_file(a.data_dir, f"HN{yy}_ALL")), ["ID", "age", "sex", "BE5_1", "wt_tot", "HE_wt", "psu"])
        p = p[["ID", "age", "sex", "BE5_1", "wt_tot", "HE_wt", "psu"]].copy()
        for c in ("age", "sex", "BE5_1", "wt_tot", "HE_wt"):
            p[c] = pd.to_numeric(p[c], errors="coerce")
        p["year"] = y
        P.append(p)
        rc = c1.read_rc(au.find_file(a.data_dir, f"HN{yy}_24RC"))
        rc["year"] = y
        R.append(rc)
    res = run(pd.concat(P, ignore_index=True), pd.concat(R, ignore_index=True), content, screened)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"Wrote aggregate caffeine v2 report to {a.out}")
    return 0



# ====================================================================== FG-P2-003-2: domestic evidence (v2b)
def per_serving_to_100g(mg_per_serving: float, serving_g: float | None, serving_unit: str = "g",
                        density_g_per_ml: float | None = None) -> float:
    """mg per 100 g from a per-serving value. Refuses to convert without a confirmed serving weight in g,
    and refuses mL servings without a density (FG-P2-003-2 K1)."""
    if serving_g is None or not np.isfinite(serving_g) or serving_g <= 0:
        raise ValueError("serving weight in g not confirmed; no conversion")
    if serving_unit.lower() == "ml":
        if density_g_per_ml is None:
            raise ValueError("mL serving without density; no conversion")
        serving_g = serving_g * density_g_per_ml
    elif serving_unit.lower() != "g":
        raise ValueError(f"unknown serving unit {serving_unit}")
    return 100.0 * mg_per_serving / serving_g


# Rows whose domestic source, basis and unit were confirmed (2026-11-29).
DOMESTIC_ROWS = [
    {"code": "15087", "name_must_contain": "아메리카노", "caffeine_mg_per_100g": 42.5, "match_type": "domestic_category",
     "source_id": "MFDS K-FIND D220-748080000-0075 커피_아메리카노 핫(HOT) (카페띠아모); 42.50 mg/100 g; 생성 2025-01-02, 기준 2026-09-29",
     "source_url": "https://various.foodsafetykorea.go.kr/nutrient/general/food/detail.do?searchFoodCd=D220-748080000-0075&searchMonthCd=AVG&searchRegionCd=ZZ",
     "source_date": "2026-09-29", "confidence": "medium (one domestic cafe product used for a generic code)",
     "reviewer_note": "Domestic single-product value applied to the generic americano code; replaces USDA brewed coffee 40 mg/100 g"},
]
# Regular sweetened coffee-mix sticks. KCA regular coffee-mix range 41.9-53.8 mg/stick (researcher-provided; Claude could
# not open the KCA page). Serving weight: 12 g per powder stick is the conversion basis; the unit check that supports it
# (24RC record level, aggregate) is recorded in the local report only.
STICK_G = 12.0
MIX_REGEX = r"^커피믹스,(?!.*(?:디카페인|카푸치노|아이스커피믹스 블랙|부드러운블랙|스위트아메리카노|카페라떼|라떼)).*|^커피, 커피가루, 설탕, 크림, 인스턴트$"
MIX_LOW = per_serving_to_100g(41.9, STICK_G)
MIX_HIGH = per_serving_to_100g(53.8, STICK_G)
MIX_ROW = {"name_regex": MIX_REGEX, "match_type": "domestic_category", "low": MIX_LOW, "high": MIX_HIGH,
           "source_id": "KCA coffee-mix product test, regular mix 41.9-53.8 mg/stick (researcher-provided, not opened by Claude); "
                        "12 g/stick conversion basis (unit check in the local report)",
           "source_url": "https://www.kca.go.kr/", "source_date": None,
           "confidence": "low-medium (range; value = range-centre assumption unless level=low/high)",
           "reviewer_note": "Sweetened regular coffee-mix stick; mg/stick / 12 g x 100"}


# Comparison-only domestic figures (not opened by Claude; never converted to mg/100 g).
KCA_COMPARISON = {"americano_mg_per_cup_mean": 125, "cold_brew_mg_per_cup_mean": 212,
                  "coffee_mix_regular_mg_per_stick": [41.9, 53.8], "coffee_mix_latte_mg_per_stick": [25.0, 47.3],
                  "status": "researcher-provided (KCA product tests); serving size and test date not confirmed by Claude; comparison only"}


def apply_domestic(table: pd.DataFrame, rows: list[dict] | None = None, level: str = "mid", with_mix: bool = True) -> pd.DataFrame:
    """Return a v2b table: domestic rows override matching codes in every year; unmatched rows unchanged.
    level picks the coffee-mix value: 'mid' (range-centre assumption), 'low' or 'high'."""
    t = table.copy()
    t["code"] = t["code"].astype(str).str.zfill(5)
    t = t.astype({"low": object, "high": object, "source_date": object})
    for r in rows if rows is not None else DOMESTIC_ROWS:
        m = (t.code == r["code"]) & t.name.astype(str).str.contains(r["name_must_contain"])
        if not m.any():
            continue
        for k in ("caffeine_mg_per_100g", "match_type", "source_id", "source_url", "source_date", "confidence", "reviewer_note"):
            t.loc[m, k] = r[k]
        t.loc[m, ["low", "high"]] = None
    if with_mix and rows is None:
        m = t.name.astype(str).str.contains(MIX_REGEX, regex=True)
        val = {"mid": (MIX_LOW + MIX_HIGH) / 2, "low": MIX_LOW, "high": MIX_HIGH}[level]
        for k in ("match_type", "source_id", "source_url", "source_date", "confidence"):
            t.loc[m, k] = MIX_ROW[k]
        t.loc[m, "caffeine_mg_per_100g"] = val
        t.loc[m, "low"], t.loc[m, "high"] = MIX_LOW, MIX_HIGH
        t.loc[m, "reviewer_note"] = MIX_ROW["reviewer_note"] + f"; level={level}"
    errs = validate_v2(t)
    if errs:
        raise ValueError(f"v2b invalid: {errs}")
    return t


if __name__ == "__main__":
    sys.exit(main())
