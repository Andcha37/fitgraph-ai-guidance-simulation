"""FitGraph research — FG-P2-003-1 Workstream A: strength (e1RM) model v2.

Public data only. Plan and criteria: docs/validation_003_1.md. The 003 model
(strength_model.py, "L0") is kept unchanged for reproduction.

Marginal models for log e1RM of lift l, sex s, bodyweight BW, at standard-normal score z:
  L0  a + b*log BW + sigma*z                                   (003 parameters, common sigma)
  L1  mu(BW) + sigma(BW)*z; per-cell lognormal (mu_b, sigma_b>0), mu and log sigma linear in log(mid)
  Q   published log q_p at p=.25/.50/.75/.90 (z knots), linear in z between knots and, for each knot,
      linear in log(mid) between bodyweight cells. Tails beyond the knots are an ASSUMPTION:
        T1 extend the edge slope (zero slope -> L1 sigma), T2 use L1 sigma(BW)
  Bodyweights outside the covered cells use the boundary cell (bw_extrapolated=True).
Age (an ASSUMPTION; GymStreak has no joint age x bodyweight table):
  log Q(p | age, BW) = log Q_bw(p | BW) + g(age)
  AGE_NEAREST g = band log-median minus sex log-median; beyond coverage the nearest band (main)
  AGE_ZERO    g = 0
  AGE_TREND   beyond coverage, linear in age with the slope of the last two covered bands
Dependence: Gaussian copula on z with R_lambda = (1-lambda) I + lambda R, R = rank normal-score
correlation of OpenPowerlifting residuals (raw SBD athletes; first meet per lifter). Not a Korean
or general-population estimate.
Bounds (engineering, not physiological): e1RM/BW within bench 0.1-2.5, squat 0.15-3.5,
deadlift 0.15-4.0. Out-of-bounds draws are redrawn jointly; at most MAX_DRAWS per person, then error.
Participation and measurement are NOT modelled: those fields stay null (unknown), observed e1RM is null.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strength_model as sm  # noqa: E402

SM2_VERSION = "0.2.0"
LIFTS = list(sm.LIFTS)
PCTS = [0.25, 0.50, 0.75, 0.90]
PK = ["p25_kg", "p50_kg", "p75_kg", "p90_kg"]
ZK = np.array([NormalDist().inv_cdf(p) for p in PCTS])
BOUNDS = {"bench": (0.1, 2.5), "squat": (0.15, 3.5), "deadlift": (0.15, 4.0)}
MAX_DRAWS = 1000
MODELS = ("L0", "L1", "Q_T1", "Q_T2")
AGE_SCEN = ("AGE_NEAREST", "AGE_ZERO", "AGE_TREND")
_ND = NormalDist()
_phi_inv = np.vectorize(_ND.inv_cdf)


# ------------------------------------------------------------------ fitting
def check_quantiles(q: np.ndarray) -> str:
    if not np.all(np.isfinite(q)) or np.any(q <= 0):
        return "invalid"
    d = np.diff(q)
    if np.any(d < 0):
        return "non_monotone"
    return "ties" if np.any(d == 0) else "ok"


def fit_cells(csv_path: Path) -> dict:
    d = pd.read_csv(csv_path)
    out: dict = {"source": "GymStreak b5_strength_standards.csv (CC BY 4.0)", "audit": {}, "lifts": {}}
    a = out["audit"]
    a["columns"] = list(d.columns)
    a["duplicate_rows"] = int(d.duplicated(["split", "ex", "sex", "band"]).sum())
    stat = d[PK].apply(lambda r: check_quantiles(r.to_numpy(float)), axis=1)
    a["quantile_status_counts"] = stat.value_counts().to_dict()
    a["non_usable_rows"] = d.loc[stat.isin(["invalid", "non_monotone"]), ["split", "ex", "sex", "band"]].to_dict("records")
    a["note"] = ("Each user can appear in several lifts and splits; cells are not independent samples. "
                 "App best-set e1RM over 12 months is an observation, not the current 1RM.")
    d = d[~stat.isin(["invalid", "non_monotone"])]
    for lift, ex in sm.LIFTS.items():
        for sx, s in sm.SEXMAP.items():
            c = d[(d.ex == ex) & (d.sex == sx)]
            sexrow = c[c.split == "sex"].iloc[0]
            bw = c[c.split == "sex_x_bodyweight"].copy()
            bw["lo"], bw["hi"], bw["mid"] = zip(*bw.band.map(sm.band_mid))
            bw = bw.sort_values("mid")
            cells = []
            for r in bw.itertuples():
                q = np.array([getattr(r, k) for k in PK], float)
                f = sm.fit_lognormal_quantiles(pd.Series(dict(zip(PK, q))))
                cells.append({"band": r.band, "lo": r.lo, "hi": r.hi + 1, "mid": r.mid, "n_users": int(r.n_users),
                              "logq": np.log(q).tolist(), "status": check_quantiles(q),
                              "l1_mu": f["mu"], "l1_sigma": max(f["sigma"], 1e-6), "l1_max_rel_err": f["max_rel_err"]})
            age = c[c.split == "sex_x_age"].copy()
            age["lo_a"] = age.band.map(lambda b: int(b.split("-")[0]))
            age = age.sort_values("lo_a")
            lmed_sex = math.log(float(sexrow.p50_kg))
            bands = [{"band": r.band, "lo": int(r.band.split("-")[0]), "hi": int(r.band.split("-")[1]),
                      "g": math.log(float(r.p50_kg)) - lmed_sex, "n_users": int(r.n_users),
                      "logq": np.log([getattr(r, k) for k in PK]).tolist()} for r in age.itertuples()]
            out["lifts"].setdefault(lift, {})[str(s)] = {
                "bw_cells": cells, "age_bands": bands,
                "sex_logq": np.log(sexrow[PK].to_numpy(float)).tolist(), "sex_n_users": int(sexrow.n_users),
                "age_g_definition": "sex x age-band log median minus sex log median (median-based; 003 used fitted mu)"}
    return out


def opl_dependence_v2(zip_path: Path, equipment: str = "Raw", min_age: int = 18, max_age: int = 64) -> dict:
    z = zipfile.ZipFile(zip_path)
    name = [i for i in z.namelist() if i.endswith(".csv")][0]
    use = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg", "Best3SquatKg", "Best3BenchKg",
           "Best3DeadliftKg", "Date"]
    parts = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=use, chunksize=500_000, low_memory=False):
            ch = ch[(ch.Event == "SBD") & (ch.Equipment == equipment) & ch.Sex.isin(["M", "F"])]
            ch = ch[ch.Age.between(min_age, max_age) & (ch.BodyweightKg > 0)]
            for c in sm.OPL_COLS.values():
                ch = ch[ch[c] > 0]
            parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    audit = {"n_entries": int(len(d)),
             "names_with_disambiguation_suffix": int(d.Name.str.contains(r" #\d+$", regex=True).sum()),
             "note": "OpenPowerlifting marks same-name different lifters with ' #n' suffixes; Name is used as the lifter key."}
    sx_per_name = d.groupby("Name").Sex.nunique()
    conflict = set(sx_per_name[sx_per_name > 1].index)
    audit["names_with_sex_conflict"] = len(conflict)
    d = d[~d.Name.isin(conflict)]
    d = d.sort_values(["Date", "Name"]).drop_duplicates("Name", keep="first")
    audit["n_lifters_first_meet"] = int(len(d))
    out = {"source": f"OpenPowerlifting {name} (public domain)",
           "filter": f"Event=SBD, Equipment={equipment}, age {min_age}-{max_age}, all three lifts > 0, BW > 0, "
                     "sex-conflicting names excluded, first meet per lifter",
           "audit": audit, "order": LIFTS, "by_sex": {}}
    for sx, s in (("M", 1), ("F", 2)):
        x = d[d.Sex == sx]
        L = np.log(x[[sm.OPL_COLS[k] for k in LIFTS]].to_numpy(float))
        X = np.column_stack([np.ones(len(x)), np.log(x.BodyweightKg), x.Age, x.Age ** 2])
        beta, *_ = np.linalg.lstsq(X, L, rcond=None)
        res = L - X @ beta
        n = len(x)
        ranks = np.column_stack([pd.Series(res[:, j]).rank(method="average").to_numpy() for j in range(3)])
        ns = _phi_inv((ranks - 0.5) / n)
        R_ns = np.corrcoef(ns.T)
        R_p = np.corrcoef(res.T)
        R_sp = np.corrcoef(ranks.T)
        ev = np.linalg.eigvalsh(R_ns)
        out["by_sex"][str(s)] = {"n_lifters": int(n), "R_normal_score": R_ns.round(4).tolist(),
                                 "R_pearson_resid": R_p.round(4).tolist(), "R_spearman_resid": R_sp.round(4).tolist(),
                                 "eigenvalues_R_normal_score": ev.round(4).tolist(), "positive_definite": bool(ev.min() > 0)}
    return out


def fit_v2(gymstreak: Path, opl_zip: Path, l0_params: dict) -> dict:
    return {"version": SM2_VERSION, "marginals": fit_cells(gymstreak), "dependence": opl_dependence_v2(opl_zip),
            "l0": {"marginals": {"lifts": l0_params["marginals"]["lifts"]}},
            "bounds_bw_multiple": BOUNDS, "max_draws_per_person": MAX_DRAWS}


# ------------------------------------------------------------------ evaluation of log quantiles
def _interp_cells(cells: list, bw: np.ndarray, exclude: int | None = None):
    """Per-person knot log-quantiles (n x 4), L1 mu and log sigma (n), and bw_extrapolated flag."""
    cs = [c for i, c in enumerate(cells) if i != exclude]
    x = np.log([c["mid"] for c in cs])
    lb = np.log(bw)
    Y = np.array([c["logq"] for c in cs])                 # k x 4
    knots = np.column_stack([np.interp(lb, x, Y[:, j]) for j in range(4)])   # np.interp holds ends constant
    mu = np.interp(lb, x, [c["l1_mu"] for c in cs])
    lsig = np.interp(lb, x, np.log([c["l1_sigma"] for c in cs]))
    lo, hi = min(c["lo"] for c in cells), max(c["hi"] for c in cells)
    return knots, mu, np.exp(lsig), (bw < lo) | (bw >= hi)


def q_logvalue(knots: np.ndarray, sig: np.ndarray, z: np.ndarray, tail: str) -> np.ndarray:
    """Q inverse CDF on the log scale at standard-normal score z (vectorised)."""
    out = np.empty_like(z, dtype=float)
    inner = (z >= ZK[0]) & (z <= ZK[-1])
    for j in range(3):
        m = inner & (z >= ZK[j]) & (z <= ZK[j + 1])
        t = (z[m] - ZK[j]) / (ZK[j + 1] - ZK[j])
        out[m] = knots[m, j] + t * (knots[m, j + 1] - knots[m, j])
    lo, hi = z < ZK[0], z > ZK[-1]
    if tail == "T1":
        s_lo = (knots[:, 1] - knots[:, 0]) / (ZK[1] - ZK[0])
        s_hi = (knots[:, 3] - knots[:, 2]) / (ZK[3] - ZK[2])
        s_lo = np.where(s_lo > 0, s_lo, sig)
        s_hi = np.where(s_hi > 0, s_hi, sig)
    elif tail == "T2":
        s_lo = s_hi = sig
    else:
        raise ValueError(tail)
    out[lo] = knots[lo, 0] + s_lo[lo] * (z[lo] - ZK[0])
    out[hi] = knots[hi, 3] + s_hi[hi] * (z[hi] - ZK[-1])
    return out


def age_g(p: dict, age: np.ndarray, scen: str) -> tuple[np.ndarray, np.ndarray]:
    bands = p["age_bands"]
    g = np.full(age.shape, np.nan)
    for b in bands:
        m = (age >= b["lo"]) & (age <= b["hi"])
        g[m] = b["g"]
    lo_b, hi_b = bands[0], bands[-1]
    below, above = age < lo_b["lo"], age > hi_b["hi"]
    g[below] = lo_b["g"]
    if scen == "AGE_TREND" and len(bands) >= 2:
        b1, b2 = bands[-2], bands[-1]
        slope = (b2["g"] - b1["g"]) / (((b2["lo"] + b2["hi"]) / 2) - ((b1["lo"] + b1["hi"]) / 2))
        g[above] = hi_b["g"] + slope * (age[above] - hi_b["hi"])
    else:
        g[above] = hi_b["g"]
    if scen == "AGE_ZERO":
        g = np.zeros_like(g)
    return g, below | above


def log_e1rm(sp2: dict, model: str, lift: str, sex: int, bw: np.ndarray, z: np.ndarray, g: np.ndarray,
             exclude: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    p = sp2["marginals"]["lifts"][lift][str(sex)]
    knots, mu, sig, bwx = _interp_cells(p["bw_cells"], bw, exclude)
    if model == "L0":
        q = sp2["l0"]["marginals"]["lifts"][lift][str(sex)]
        base = q["a"] + q["b"] * np.log(bw) + q["sigma"] * z
        lo, hi = q["bw_range_kg"]
        bwx = (bw < lo) | (bw >= hi + 1)
    elif model == "L1":
        base = mu + sig * z
    elif model in ("Q_T1", "Q_T2"):
        base = q_logvalue(knots, sig, z, model[-2:])
    else:
        raise ValueError(model)
    return base + g, bwx


def corr_lambda(sp2: dict, sex: int, lam: float, which: str = "R_normal_score") -> np.ndarray:
    R = np.array(sp2["dependence"]["by_sex"][str(sex)][which])
    return (1 - lam) * np.eye(3) + lam * R


# ------------------------------------------------------------------ generation
def body_corr_factor(R: np.ndarray, rho) -> np.ndarray:
    """Cholesky factor of R - r r^T, r = rho*1 (scalar, FG-P2-003-2) or a per-lift vector (FG-P2-003-3).
    Raises ValueError if not positive definite."""
    r = np.full(3, float(rho)) if np.isscalar(rho) else np.asarray(rho, float)
    M = R - np.outer(r, r)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"R_lambda - r r^T not positive definite for r={r.tolist()}") from e


def draw(sp2: dict, model: str, sex: np.ndarray, age: np.ndarray, bw: np.ndarray, rng: np.random.Generator,
         lam: float = 0.75, age_scen: str = "AGE_NEAREST", max_draws: int = MAX_DRAWS,
         body_score: np.ndarray | None = None, rho=0.0) -> tuple[dict, dict]:
    """Latent e1RM (kg) for three lifts with joint rejection. Returns (columns, meta).
    Optional body-score copula (sensitivity): z = rho*A*1 + L_rho eps with L_rho L_rho^T = R_lambda - rho^2 11^T."""
    rvec = np.full(3, float(rho)) if np.isscalar(rho) else np.asarray(rho, float)
    has_r = bool(np.any(rvec != 0.0))
    if has_r and body_score is None:
        raise ValueError("rho != 0 needs body_score")
    n = len(sex)
    val = np.full((n, 3), np.nan)
    flags = {"age_extrapolated": np.zeros(n, bool), **{f"bw_extrapolated_{l}": np.zeros(n, bool) for l in LIFTS}}
    rej_total, rej_by_lift = 0, {l: 0 for l in LIFTS}
    rej_rows = []
    for s in (1, 2):
        idx = np.where(sex == s)[0]
        if not len(idx):
            continue
        Rl = corr_lambda(sp2, s, lam)
        Lc = np.linalg.cholesky(Rl) if not has_r else body_corr_factor(Rl, rvec)
        gs = {}
        for l in LIFTS:
            g, ax = age_g(sp2["marginals"]["lifts"][l][str(s)], age[idx].astype(float), age_scen)
            gs[l] = g
            flags["age_extrapolated"][idx] |= ax
        pending = idx.copy()
        tries = np.zeros(n, int)
        while len(pending):
            tries[pending] += 1
            if tries[pending].max() > max_draws:
                raise RuntimeError(f"rejection cap {max_draws} reached for {int((tries > max_draws).sum())} people")
            z = rng.standard_normal((len(pending), 3)) @ Lc.T
            if has_r:
                z = z + np.asarray(body_score, float)[pending][:, None] * rvec[None, :]
            pos = np.searchsorted(idx, pending)
            v = np.empty((len(pending), 3))
            ok = np.ones(len(pending), bool)
            for j, l in enumerate(LIFTS):
                lv, bwx = log_e1rm(sp2, model, l, s, bw[pending], z[:, j], gs[l][pos])
                v[:, j] = np.exp(lv)
                flags[f"bw_extrapolated_{l}"][pending] = bwx
                r = v[:, j] / bw[pending]
                okj = (r >= BOUNDS[l][0]) & (r <= BOUNDS[l][1])
                rej_by_lift[l] += int((~okj).sum())
                ok &= okj
            bad = pending[~ok]
            rej_total += len(bad)
            if len(bad):
                rej_rows.append(bad)
            val[pending[ok]] = v[ok]
            pending = bad
    cols = {f"latent_e1rm_{l}_kg": np.round(val[:, j], 1) for j, l in enumerate(LIFTS)}
    cols.update(flags)
    rr = np.concatenate(rej_rows) if rej_rows else np.array([], int)
    meta = {"model": model, "lambda": lam, "age_scenario": age_scen, "rho_body": rvec.tolist() if has_r else 0.0, "rejections": rej_total,
            "rejection_rate_per_person": rej_total / n if n else float("nan"),
            "rejection_rate_per_proposal": rej_total / (n + rej_total) if n else float("nan"),
            "rejections_by_lift_component": rej_by_lift, "rejected_person_index": rr}
    return cols, meta


def add_strength_v2(pop: pd.DataFrame, sp2: dict, seed, model: str = "Q_T1", lam: float = 0.75,
                    age_scen: str = "AGE_NEAREST", rho=0.0, body_score: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    cols, meta = draw(sp2, model, pop.sex.to_numpy(int), pop.age.to_numpy(float), pop.HE_wt.to_numpy(float),
                      rng, lam, age_scen, body_score=body_score, rho=rho)
    out = pop.copy()
    for k, v in cols.items():
        out[k] = v
    for l in LIFTS:
        out[f"exercise_participation_{l}"] = pd.array([pd.NA] * len(out), dtype="boolean")
        out[f"measurement_available_{l}"] = pd.array([pd.NA] * len(out), dtype="boolean")
        out[f"observed_e1rm_{l}_kg"] = np.nan
    out["strength_source"] = "GymStreak b5 (app users, Epley 1-10 reps) + OpenPowerlifting rank copula"
    r_any = (np.any(np.asarray(rho, float) != 0)) if not np.isscalar(rho) else bool(rho)
    out["strength_assumption_id"] = f"{model}|{age_scen}|lambda={lam}" + (f"|r={np.round(np.atleast_1d(rho), 3).tolist()}" if r_any else "")
    meta = {k: v for k, v in meta.items() if k != "rejected_person_index"}
    meta["participation"] = ("unknown: no source with a defined denominator for Korean adults; fields are null, "
                             "observed e1RM is null (never 0)")
    return out, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gymstreak", type=Path, required=True)
    ap.add_argument("--opl-zip", type=Path, required=True)
    ap.add_argument("--l0", type=Path, default=Path("results/strength_params.json"))
    ap.add_argument("--out", type=Path, default=Path("results/v003_1/strength_params_v2.json"))
    a = ap.parse_args(argv)
    sp2 = fit_v2(a.gymstreak, a.opl_zip, json.loads(a.l0.read_text(encoding="utf-8")))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(sp2, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
