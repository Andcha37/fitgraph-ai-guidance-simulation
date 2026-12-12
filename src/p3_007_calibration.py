"""FG-P3-007 physiology estimates (docs/validation_p3_007_prereg.md section 1, P1-P8).

P1 joint k_M / tau_M  full 13-state ODE; k_M solved per tau_M at Benito's 10.5-week level, tau_M from the trajectory SHAPE
                      of Roberts et al. 2026 (SportRxiv 910, text p15-16: ~5.6 % at 6 wk, 6.98 % at 10, ~7.5 % at 12,
                      ~8.9 % at 20, ~9.4 % at 24, ~10.5 % at 36, ~12.6 % at 78 weeks; local muscle size, lnRR model with
                      linear + log exposure). 78 weeks is held out.
P2 E8 elasticity      Marques et al. 2025/26 (PMC12893175) within-participant LMM: KE 1RM per quadriceps volume beta 0.03
                      kg/cm3 (95 % CI 0.03-0.04; reported to 2 decimals) and Table 1 means.
P3 E7 RIR             Robinson et al. 2024 OSF 7knsj data (local), inverse-variance WLS of lnRR on average RIR + covariates,
                      study-clustered SE; pre-post correlation from pre/post/delta SDs as in the authors' script, missing
                      ones imputed by the outcome-specific mean (Fisher z).
P4 E5 deadlift        Ferreira et al. 2022 (Nutrients 14:4921) ES vs placebo at 6 mg/kg (squat 0.52, deadlift 0.60).
P5 E2                 Liao et al. 2021 Table 2 + random-effects pooling of within-person partial correlations (TST -> PA)
                      of the Sleep-PA meta-analysis data (OSF w6uy5, local).
P7 E4b                joint fit to Nedeltcheva 2010 and Wang 2018 (sleep restriction during caloric restriction).
P8 E6 -> 1RM          Morton 2018 contrast re-predicted with the P2 elasticity.
Output: calibration/p3_007_estimates.json (committed; numbers from published tables only, no restricted data).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_005_calibration as c5  # noqa: E402
import p3_006_calibration as c6  # noqa: E402
import p3_006_paths as px  # noqa: E402
import system_v3 as s3  # noqa: E402
from energy_baseline import faucon_ecf  # noqa: E402
from physiology_hall import KCAL, HallParams, body_weight, delta_from_pal, make_baseline, mifflin_rmr_kcal  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")
OUT = os.path.join(ROOT, "calibration", "p3_007_estimates.json")

# ------------------------------------------------------------------ P1
ROBERTS = {6: 5.6, 10: 6.98, 12: 7.5, 20: 8.9, 24: 9.4, 36: 10.5, 78: 12.6}   # % (model posterior means, text)
FIT_WEEKS = (6, 12, 20, 24, 36)
HOLDOUT = 78


def _traj(tau: float, k: float, weeks=(6, 10, 12, 20, 24, 36, 78)) -> dict:
    return {w: c5.delta_M(tau, k, float(w)) for w in weeks}


def kM_tau_profile(taus=(4, 6, 8, 10, 13, 16, 20, 26, 32, 39, 52, 65, 78, 104, 156)) -> dict:
    target = {w: math.log(ROBERTS[w] / ROBERTS[10]) for w in ROBERTS}
    rows = []
    for tau in taus:
        k = c5.fit_k(float(tau))
        tr = _traj(float(tau), k)
        res = {w: math.log(tr[w] / tr[10]) - target[w] for w in FIT_WEEKS}
        rows.append(dict(tau=float(tau), k_M=k, sse=float(sum(v * v for v in res.values())), resid=res,
                         ratio_78=tr[78] / tr[10], dM={w: tr[w] for w in tr}))
    best = min(rows, key=lambda r: r["sse"])
    i = rows.index(best)
    lo, hi = rows[max(0, i - 1)]["tau"], rows[min(len(rows) - 1, i + 1)]["tau"]

    def sse_of(lt):
        t = math.exp(lt)
        k = c5.fit_k(t)
        tr = _traj(t, k, (6, 10, 12, 20, 24, 36))
        return sum((math.log(tr[w] / tr[10]) - target[w]) ** 2 for w in FIT_WEEKS)
    r = minimize_scalar(sse_of, bounds=(math.log(lo), math.log(hi)), method="bounded", options=dict(xatol=1e-4))
    tau_hat, sse_min = math.exp(r.x), float(r.fun)
    s2 = sse_min / (len(FIT_WEEKS) - 1)
    crit = sse_min + 3.84 * s2

    def edge(a, b):
        fa, fb = sse_of(a) - crit, sse_of(b) - crit
        return math.exp(brentq(lambda z: sse_of(z) - crit, a, b, xtol=1e-4)) if fa * fb < 0 else None
    lt = r.x
    ci_lo = edge(math.log(2.0), lt) if sse_of(math.log(2.0)) > crit else None
    ci_hi = edge(lt, math.log(400.0)) if sse_of(math.log(400.0)) > crit else None
    k_hat = c5.fit_k(tau_hat)
    tr = _traj(tau_hat, k_hat)
    pred78, obs78 = tr[78] / tr[10], ROBERTS[78] / ROBERTS[10]
    return dict(source="Roberts et al. 2026 SportRxiv 910 (text p15-16) shape; Benito 2020 level 1.11 kg at 10.5 wk",
                grid=[{k: v for k, v in r.items() if k != "dM"} for r in rows], tau_hat=tau_hat, k_hat=k_hat, sse_min=sse_min,
                residual_var=s2, ci95_tau=(ci_lo, ci_hi), bounded=ci_lo is not None and ci_hi is not None,
                fit_ratios_model={w: tr[w] / tr[10] for w in FIT_WEEKS}, fit_ratios_obs={w: ROBERTS[w] / ROBERTS[10] for w in FIT_WEEKS},
                holdout_78=dict(model_ratio=pred78, obs_ratio=obs78, rel_err=pred78 / obs78 - 1), dM_kg=tr,
                note="local % (Roberts) enters only as a ratio to week 10 (proportional transport to whole-body SMM)")


# ------------------------------------------------------------------ P2
def e8_elasticity() -> dict:
    M_pre, M_post, S_pre, S_post = 1980.2, 2217.7, 52.2, 66.7          # Table 1 (cm3, kg)
    Mb, Sb = (M_pre + M_post) / 2, (S_pre + S_post) / 2
    beta, lo, hi = 0.03, 0.025, 0.045                                  # CI 0.03-0.04 widened by the 2-decimal rounding
    a = beta * Mb / Sb
    return dict(source="Marques 2025/26 MSSE (PMC12893175) LMM: KE 1RM on quadriceps volume, within participant, n 39",
                beta_kg_per_cm3=beta, beta_interval=(lo, hi), M_mid_cm3=Mb, S_mid_kg=Sb, a_hat=a, a_interval=(lo * Mb / Sb, hi * Mb / Sb),
                total_ratio_dlnS_dlnM=math.log(S_post / S_pre) / math.log(M_post / M_pre),
                std_beta=0.88, note="a = beta * M/S at the midpoint means; the total ratio (2.2) includes neural gains and is not used")


# ------------------------------------------------------------------ P3
def _lnrr(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ("pre.mean", "post.mean", "pre.sd", "post.sd", "delta.sd", "n", "avg.rir", "sets.week", "load.set", "weeks"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ri = (d["pre.sd"] ** 2 + d["post.sd"] ** 2 - d["delta.sd"] ** 2) / (2 * d["pre.sd"] * d["post.sd"])
    ri = ri.where(ri.between(-1, 1))
    for out in ("Strength", "Hypertrophy"):
        msk = d.outcome == out
        z = np.arctanh(ri[msk].clip(-0.999, 0.999)).dropna()
        ri.loc[msk & ri.isna()] = float(np.tanh(z.mean())) if len(z) else 0.7
    d["ri"] = ri
    d["yi"] = np.log(d["post.mean"] / d["pre.mean"])
    d["vi"] = (d["pre.sd"] ** 2 / (d["n"] * d["pre.mean"] ** 2) + d["post.sd"] ** 2 / (d["n"] * d["post.mean"] ** 2)
               - 2 * d["ri"] * d["pre.sd"] * d["post.sd"] / (d["n"] * d["pre.mean"] * d["post.mean"]))
    return d


def e7_rir() -> dict:
    import statsmodels.api as sm
    p = os.path.join(EXT, "robinson2024_osf", "V2.PTF.Data.xlsx")
    if not os.path.exists(p):
        return dict(status="not accessible", reason="local OSF data missing")
    d = _lnrr(pd.read_excel(p))
    out = {}
    for outc in ("Hypertrophy", "Strength"):
        x = d[(d.outcome == outc)].dropna(subset=["yi", "vi", "avg.rir", "sets.week", "weeks"])
        x = x[x.vi > 0]
        x = x.assign(trained=(x["train.status"].astype(str).str.lower().str.startswith("trained")).astype(float),
                     load=x["load.set"].fillna(x["load.set"].median()))
        X = sm.add_constant(x[["avg.rir", "sets.week", "weeks", "trained", "load"]].astype(float))
        tau2 = 0.0
        for _ in range(50):                                   # method-of-moments tau2 for the residual heterogeneity
            w = 1.0 / (x.vi + tau2)
            fit = sm.WLS(x.yi, X, weights=w).fit()
            q = float(np.sum(w * fit.resid ** 2))
            dfree = len(x) - X.shape[1]
            c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
            new = max(0.0, (q - dfree) / c) if c > 0 else 0.0
            if abs(new - tau2) < 1e-10:
                break
            tau2 = new
        fit = sm.WLS(x.yi, X, weights=1.0 / (x.vi + tau2)).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(x.study)[0]))
        b, se = float(fit.params["avg.rir"]), float(fit.bse["avg.rir"])
        out[outc] = dict(n_effects=int(len(x)), n_studies=int(x.study.nunique()), slope_lnRR_per_RIR=b, se=se,
                         ci95=(b - 1.96 * se, b + 1.96 * se), tau2=tau2, mean_lnRR=float(np.average(x.yi, weights=1 / (x.vi + tau2))),
                         rir_range=(float(x["avg.rir"].min()), float(x["avg.rir"].max())),
                         rel_slope_per_RIR=b / float(np.average(x.yi, weights=1 / (x.vi + tau2))),
                         ci_excludes_0=bool((b - 1.96 * se) * (b + 1.96 * se) > 0))
    return dict(source="Robinson et al. 2024 Sports Med, OSF 7knsj V2.PTF.Data.xlsx (local); WLS with moment tau2, study-clustered SE",
                covariates=["avg.rir", "sets.week", "weeks", "trained", "load.set"], **out,
                note="rel_slope = fractional change of the mean adaptation per 1 RIR; used as f_RIR = exp(rel * -(RIR - RIR_ref)) approx. linear")


# ------------------------------------------------------------------ P4
def e5_deadlift() -> dict:
    es6 = dict(squat=0.52, deadlift=0.60, bench=0.48)
    es8 = dict(squat=0.72, deadlift=0.78, bench=0.79)
    ratio6 = es6["deadlift"] / es6["squat"]
    return dict(source="Ferreira et al. 2022 Nutrients 14:4921 (abstract/results ES vs placebo; 1RM from 10-RM)", es6=es6, es8=es8,
                ratio_dl_sq_6=ratio6, ratio_dl_sq_8=es8["deadlift"] / es8["squat"], deadlift_pct=px.CAF_SQUAT * ratio6,
                note="squat +2.8 % (Grgic & Mikulic 2017, 6 mg/kg) x ES ratio; 8 mg/kg values are not used for the effect size")


# ------------------------------------------------------------------ P5
def e2_sleep_pa() -> dict:
    p = os.path.join(EXT, "sleep_pa_osf", "SleepPA_data.csv")
    res = dict(liao=dict(coef_logit_per_min=-0.002, se=0.001, predictor="mean sleep of two prior nights (min)",
                         outcome="any vs no active minutes next day (multilevel logistic, piece 1)", n=105,
                         coef_logit_per_h=-0.12))
    if os.path.exists(p):
        d = pd.read_csv(p, sep=";", decimal=",")
        x = d[(d.Subgroup == "TST_PA") & (d.Moderator == "WP")].copy()
        z, v = x["Partial Correlation (z)"].astype(float), x["Variance"].astype(float)
        w = 1 / v
        zf = float(np.sum(w * z) / np.sum(w))
        q = float(np.sum(w * (z - zf) ** 2))
        c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
        tau2 = max(0.0, (q - (len(x) - 1)) / c) if c > 0 else 0.0
        wr = 1 / (v + tau2)
        zr = float(np.sum(wr * z) / np.sum(wr))
        se = float(math.sqrt(1 / np.sum(wr)))
        res["meta_wp_tst_pa"] = dict(k=int(len(x)), n_studies=int(x.studyID.nunique()), r=math.tanh(zr), ci95=(math.tanh(zr - 1.96 * se), math.tanh(zr + 1.96 * se)),
                                     tau2=tau2, note="random effects (DL) on Fisher z; effect sizes not independent within studies")
    res["leota_direction"] = "shorter-than-usual sleep -> more next-day MVPA (PNAS 2025 abstract)"
    return res


# ------------------------------------------------------------------ P7
WANG = dict(age=45.0, bw=94.0, fat=39.0, height_cm=165.0, male=False, pal=1.5, days=56, tst_ctl=7.0, sr_min=57.0, sr_nights=5)
WANG_OBS = dict(dW=(0.1, 0.98), dFM=(0.1, 0.65), dFFM=(-0.01, 0.35))   # (CR+SR) - CR, SE from arm SDs (Table 2, S)


def _arm(person: dict, xi: float, nights_seq, ei_kcal: float, days: int, carb: float = 0.5):
    hp = HallParams()
    rmr = mifflin_rmr_kcal(person["male"], person["bw"], person["height_cm"], person["age"]) * KCAL
    EI_b = person["pal"] * rmr
    ECF0 = float(faucon_ecf(person["male"], person["bw"], person["height_cm"], person["age"]))
    base = make_baseline(F0=person["fat"], G0=0.5, ECF0=ECF0, BW0=person["bw"], EI_b=EI_b, CI_b=carb * EI_b,
                         delta=delta_from_pal(person["pal"], rmr, person["bw"]), p=hp)
    M0 = 0.55 * (person["bw"] - person["fat"])
    m = s3.ModelV3(base=base, strength=s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3), smm=None, r_M=M0 / base.L0)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    x0 = x.copy()
    hist = [person["tst_ctl"]] * 7
    for day in range(days):
        z = px.z_sleep(float(np.mean(hist)), person["tst_ctl"])
        EI = ei_kcal * KCAL
        u = dict(EI=EI, CI=carb * EI, g=np.zeros(3), gM=0.0, delta=m.base.delta)
        if xi and z > 0:
            u["xi_p"] = xi * z
        x, _ = s3.step_day(m, x, u, day)
        hist = (hist + [nights_seq(day)])[-7:]
    W = lambda s: float(body_weight(s[0], s[1], s[2], s[3]))
    return dict(dW=W(x) - W(x0), dFM=x[0] - x0[0], dFFM=(W(x) - x[0]) - (W(x0) - x0[0]))


def wang_contrast(xi: float) -> dict:
    p = WANG
    rmr_kcal = mifflin_rmr_kcal(p["male"], p["bw"], p["height_cm"], p["age"])
    ei = 0.95 * rmr_kcal
    ctl = _arm(p, 0.0, lambda d: p["tst_ctl"], ei, p["days"])
    sr = _arm(p, xi, lambda d: p["tst_ctl"] - (p["sr_min"] / 60.0 if d % 7 < p["sr_nights"] else 0.0), ei, p["days"])
    return {k: sr[k] - ctl[k] for k in ("dW", "dFM", "dFFM")}


def e4b_joint() -> dict:
    def sse_ned(xi, omega=0.0):
        c, _, _ = c6.ned_contrast(xi)
        zbar = c6.NED["tst_ctl"] - c6.NED["tst_sr"]
        c = dict(c, dFFM=c["dFFM"] + omega * zbar, dW=c["dW"] + omega * zbar)
        return sum(((c[k] - m) / se) ** 2 for k, (m, se) in c6.NED_OBS.items())

    def sse_wang(xi, omega=0.0):
        c = wang_contrast(xi)
        zbar = WANG["sr_min"] / 60.0 * WANG["sr_nights"] / 7.0
        c = dict(c, dFFM=c["dFFM"] + omega * zbar, dW=c["dW"] + omega * zbar)
        return sum(((c[k] - m) / se) ** 2 for k, (m, se) in WANG_OBS.items())
    sse0 = sse_ned(0.0) + sse_wang(0.0)
    r1 = minimize_scalar(lambda xi: sse_ned(xi) + sse_wang(xi), bounds=(0.0, 3.0), method="bounded", options=dict(xatol=1e-5))
    xi1 = float(r1.x)
    h = 1e-3
    curv = (sse_ned(xi1 + h) + sse_wang(xi1 + h) - 2 * r1.fun + sse_ned(max(0, xi1 - h)) + sse_wang(max(0, xi1 - h))) / h ** 2
    se_xi = math.sqrt(2.0 / curv) if curv > 0 else float("inf")
    r2 = minimize(lambda v: sse_ned(max(0.0, v[0]), v[1]) + sse_wang(max(0.0, v[0]), v[1]), x0=[xi1, 0.0], method="Nelder-Mead",
                  options=dict(xatol=1e-4, fatol=1e-6))
    xi2, om2 = max(0.0, float(r2.x[0])), float(r2.x[1])
    crit = {"M0 (xi=0)": sse0, "M1 (xi)": float(r1.fun) + 2, "M2 (xi, omega)": float(r2.fun) + 4}
    return dict(source="Nedeltcheva 2010 (Table 1) + Wang 2018 Sleep zsy027 (abstract; Table 2 values S)",
                wang_person_assumption="female, 45 y, 94 kg, 39 kg fat, 165 cm (height assumed), PAL 1.5, EI = 0.95 RMR, habitual 7.0 h",
                sse_M0=sse0, M1=dict(xi=xi1, se=se_xi, sse=float(r1.fun), ned=sse_ned(xi1), wang=sse_wang(xi1)),
                M2=dict(xi=xi2, omega_kg_per_h=om2, sse=float(r2.fun)), criterion_sse_plus_2k=crit,
                selected=min(crit, key=crit.get), wang_contrast_at_M1=wang_contrast(xi1), wang_obs={k: v[0] for k, v in WANG_OBS.items()},
                xi_ci_includes_0=bool(xi1 - 1.96 * se_xi <= 0))


# ------------------------------------------------------------------ P8
def e6_morton_1rm(a: float, tau: float = 26.0) -> dict:
    al = json.load(open(os.path.join(ROOT, "calibration", "p3_006_paths.json")))["alpha_P_by_tau"][str(int(tau))]
    p = c6.morton_run(tau, al, 1.8, a8=a)
    c = c6.morton_run(tau, al, px.P_REF, a8=a)
    d = [pi - ci for pi, ci in zip(p["dS"], c["dS"])]
    return dict(a=a, dS_kg=d, mean=float(np.mean(d)), obs=(2.49, 0.64, 4.33), inside_ci=bool(0.64 <= float(np.mean(d)) <= 4.33))


def p1_scenario(tau: float = 16.3) -> dict:
    """tau_M scenario at the rounded profile minimum: k_M at Benito's level and alpha_P (Morton, isoenergetic) re-solved."""
    k = c5.fit_k(tau)
    c6.KM[str(int(tau))] = k          # in-memory only (p3_005_kM.json is not changed)
    a = c6.fit_alpha(tau)
    return dict(tau_M=tau, k_M=k, alpha_P=a["alpha_P"], tagawa_dFFM_per_0p1=a["tagawa_dFFM_per_0p1"],
                note="scenario only: the 78-week holdout fails (prereg section 4); tau_M 26 stays the reference")


def main_scenario() -> int:
    res = json.load(open(OUT))
    res["P1_scenario"] = p1_scenario()
    print(json.dumps(res["P1_scenario"], indent=1, default=float))
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    return 0


def main() -> int:
    res = dict(P2_E8=e8_elasticity(), P4_E5=e5_deadlift(), P5_E2=e2_sleep_pa(), P3_E7=e7_rir())
    print(json.dumps({k: res[k] for k in ("P2_E8", "P4_E5", "P5_E2")}, indent=1, default=float))
    print(json.dumps(res["P3_E7"], indent=1, default=float))
    res["P8_E6"] = dict(a_23=e6_morton_1rm(2 / 3), a_hat=e6_morton_1rm(res["P2_E8"]["a_hat"]))
    print(json.dumps(res["P8_E6"], indent=1, default=float))
    res["P7_E4b"] = e4b_joint()
    print(json.dumps(res["P7_E4b"], indent=1, default=float))
    res["P1_kM_tau"] = kM_tau_profile()
    print(json.dumps({k: v for k, v in res["P1_kM_tau"].items() if k != "grid"}, indent=1, default=float))
    for r in res["P1_kM_tau"]["grid"]:
        print(f"tau {r['tau']:6.1f}  k {r['k_M']:.5f}  sse {r['sse']:.4f}  r78/r10 {r['ratio_78']:.3f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_scenario() if sys.argv[1:] == ["scenario"] else main())
