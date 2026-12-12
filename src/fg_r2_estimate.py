"""FG-RESET-001-R2: literature-based estimation of the functions and parameters (docs/fg_reset_001_r2_prereg.md).

Reproducible from local files only (no download, no paid call):
  Pelland 2026 OSF 6z3xu Extracted_Data.xlsx    strength (1RM) and hypertrophy (local MT/CSA) arms        -> c_S, c_M, theta
  OpenPowerlifting mixed model (results/p3_003)  long-term calendar-time shape beta_j                       -> transfer
  Robinson 2024 OSF V2.PTF.Data.xlsx             avg.rir of RCT arms                                       -> R_nf, RIR target
  Roberts 2026 (local % trajectory, existing)    independent validation of the time shape                  -> H-V1
  Benito 2020 (+1.11 kg SMM at 10.5 wk)          whole-body level, full 13-state ODE                       -> kappa
  Morton 2018 (+0.30 kg FFM, 1.4 -> >= 1.62)     protein                                                   -> alpha_P
  Steele 2023 fit20, Currier 2023                strength checks S-V1, S-V2 (not fitted)
  GymStreak 2026 q1 / q4 aggregates              exercise selection of pi_0                                -> p_do_lift, accessory share
Output: calibration/fg_r2_estimates.json. Every value carries its status class (prereg section 1).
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
import fg_reset_physio as fp  # noqa: E402
import fg_reset_smm_shape as fs  # noqa: E402
import p3_005_params as pp  # noqa: E402
import system_v3 as s3  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA2 = os.path.join(os.path.dirname(ROOT), "fitgraph-research-data", "external")
PELLAND = os.path.join(DATA2, "pelland_osf_6z3xu", "Extracted_Data.xlsx")
ROBINSON = os.path.join(ROOT, "data", "external", "robinson2024_osf", "V2.PTF.Data.xlsx")
GYM = os.path.join(DATA2, "gymstreak")
OPL = os.path.join(ROOT, "results", "p3_003", "opl_mixed_model.json")
OUT = os.path.join(ROOT, "calibration", "fg_r2_estimates.json")

P_STAR = fp.P_STAR
B_R = fp.B_RIR_HYP
BENITO = dict(target_kg=1.11, ci=(0.519, 1.709), week=10.5)
MORTON = dict(dFFM=0.30, ci=(0.09, 0.52), weeks=13.0, P_ctrl=1.4, P_supp=1.8)
P_CAL = MORTON["P_ctrl"]
P_CAL_RANGE = (1.2, 1.6)
STEELE_FIT20 = (0.30, 0.50)
CHI1 = 3.841458820694124


# ------------------------------------------------------------------ data
def weighted_median(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def weighted_quantile(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])


def pelland(outcome: str) -> pd.DataFrame:
    """Arms with y = ln(post/pre) and its ROMC sampling variance (Pelland 1.Setup.R rule for r)."""
    d = pd.read_excel(PELLAND)
    d = d[d["outcome"] == outcome].copy()
    d["post"] = d["post.mean"].where(d["post.mean"].notna(), d["pre.mean"] + d["delta.mean"])
    d = d[(d["pre.mean"] > 0) & (d["post"] > 0) & d["n"].notna() & d["weeks"].notna() & d["sets.week.fractional"].notna()]
    r = (d["pre.sd"] ** 2 + d["post.sd"] ** 2 - d["delta.sd"] ** 2) / (2 * d["pre.sd"] * d["post.sd"])
    r = r.where(r.between(-1, 1))
    ok = r.notna()
    r_med = weighted_median(r[ok], d.loc[ok, "n"]) if ok.any() else 0.9
    d["ri"] = r.fillna(r_med)
    cv_pre = (d["pre.sd"] / d["pre.mean"])
    cv_med = weighted_median(cv_pre[cv_pre.notna()], d.loc[cv_pre.notna(), "n"])
    sd_pre = d["pre.sd"].where(d["pre.sd"].notna(), cv_med * d["pre.mean"])
    sd_post = d["post.sd"].where(d["post.sd"].notna(), sd_pre / d["pre.mean"] * d["post"])
    n = d["n"].astype(float)
    d["y"] = np.log(d["post"] / d["pre.mean"])
    d["v"] = (sd_pre ** 2 / (n * d["pre.mean"] ** 2) + sd_post ** 2 / (n * d["post"] ** 2)
              - 2 * d["ri"] * sd_pre * sd_post / (n * d["pre.mean"] * d["post"]))
    d = d[d["v"] > 0]
    d.attrs.update(r_imputed=r_med, cv_imputed=cv_med)
    return d


def robinson_rir() -> dict:
    d = pd.read_excel(ROBINSON)
    d = d[d["avg.rir"].notna() & d["n"].notna()]
    nf = d[d["rir.bucket"].astype(str).str.lower() != "failure"]
    return dict(buckets=d["rir.bucket"].value_counts().to_dict(),
                R_nf=weighted_median(nf["avg.rir"], nf["n"]),
                R_nf_iqr=(weighted_quantile(nf["avg.rir"], nf["n"], 0.25), weighted_quantile(nf["avg.rir"], nf["n"], 0.75)),
                all_median=weighted_median(d["avg.rir"], d["n"]),
                all_iqr=(weighted_quantile(d["avg.rir"], d["n"], 0.25), weighted_quantile(d["avg.rir"], d["n"], 0.75)),
                n_arms=int(len(d)), n_arms_nonfailure=int(len(nf)))


# ------------------------------------------------------------------ random-effects ML for a nonlinear mean
def ml_fit(pred, y, v, x0, names):
    """Maximum likelihood of y ~ N(pred(theta), v + tau2): returns theta, tau2, -2LL."""
    y, v = np.asarray(y, float), np.asarray(v, float)

    def nll(z):
        th, t2 = z[:-1], math.exp(z[-1])
        r = y - pred(th)
        s = v + t2
        return float(np.sum(np.log(s) + r * r / s))
    z0 = np.r_[x0, math.log(max(1e-4, np.var(y) * 0.3))]
    best = None
    for jitter in (0.0, 0.5, -0.5, 1.0):
        res = minimize(nll, z0 + jitter * np.r_[np.ones(len(x0)), 0.0], method="Nelder-Mead",
                       options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000, maxfev=40000))
        if best is None or res.fun < best.fun:
            best = res
    return dict(theta=best.x[:-1], tau2=math.exp(best.x[-1]), m2ll=float(best.fun), names=names, nll=nll, z=best.x)


def profile_ci(fit, idx, lo, hi, n=60):
    """95 % profile-likelihood interval of parameter idx (other parameters and tau2 re-maximised)."""
    z_hat = fit["z"]
    target = fit["m2ll"] + CHI1

    def prof(val):
        free = [i for i in range(len(z_hat)) if i != idx]

        def f(zf):
            z = np.array(z_hat, float)
            z[idx] = val
            z[free] = zf
            return fit["nll"](z)
        res = minimize(f, z_hat[free], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=8000))
        return res.fun
    grid = np.linspace(lo, hi, n)
    vals = np.array([prof(g) for g in grid])
    inside = grid[vals <= target]
    bounded = bool(len(inside) and inside.min() > grid[0] and inside.max() < grid[-1])
    return dict(lo=float(inside.min()) if len(inside) else None, hi=float(inside.max()) if len(inside) else None, bounded=bounded)


# ------------------------------------------------------------------ E2 strength
def opl_beta(fits, male: bool, lift: str, age: float, bw: float) -> float:
    k = f"{'M' if male else 'F'}_{lift}"
    return s3.opl_person_beta(fits[k], 1 if male else 2, lift, age, bw, 100.0, "fixed", None, 0.0)["beta"]


def strength_data():
    d = pelland("Strength")
    d = d[d["str.one.rm"] == "yes"].copy()
    fits = json.load(open(OPL))["fits"]
    sexm = d["sex.male"].astype(float)
    sexm = sexm / 100.0 if sexm.max() > 1.5 else sexm
    age = d["age"].fillna(d["age"].median()).clip(18, 64)
    bw = d["body.mass"].fillna(d["body.mass"].median())
    d["male"] = sexm.fillna(0.5) >= 0.5
    d["beta"] = [opl_beta(fits, m, "bench" if ul == "upper" else "squat", a, w)
                 for m, ul, a, w in zip(d["male"], d["upper.lower"], age, bw)]
    load = d["load.fractional"] / 100.0
    d["wL"] = [1.0 if not np.isfinite(r) else fp.w_load(r) for r in load]
    d["g"] = d["wL"] * fp.f_s(d["sets.week.fractional"].values)
    d["c_opl"] = [fits[f"{'M' if m else 'F'}_{'bench' if ul == 'upper' else 'squat'}"]["c_best_week"] for m, ul in zip(d["male"], d["upper.lower"])]
    return d


def fit_strength(d):
    pred = lambda th, dd=d: dd["beta"].values * np.log1p(dd["g"].values * dd["weeks"].values / math.exp(th[0]))
    f = ml_fit(pred, d["y"], d["v"], [math.log(0.5)], ["log_c_S"])
    ci = profile_ci(f, 0, f["theta"][0] - 4, f["theta"][0] + 4)
    c = math.exp(f["theta"][0])
    resid = d["y"].values - pred(f["theta"])
    return dict(c_S=c, ci=[math.exp(ci["lo"]), math.exp(ci["hi"])] if ci["lo"] is not None else None, bounded=ci["bounded"],
                tau2=f["tau2"], k_arms=int(len(d)), k_studies=int(d["number"].nunique()), m2ll=f["m2ll"],
                mean_resid=float(np.mean(resid)), mean_y=float(np.mean(d["y"])), mean_weeks=float(d["weeks"].mean()),
                median_V=float(d["sets.week.fractional"].median()))


def strength_cluster_bootstrap(d, B=200, seed=20261209):
    """Study-cluster bootstrap of c_S (arms of one study are correlated; the profile CI ignores that)."""
    rng = np.random.default_rng(seed)
    studies = d["number"].unique()
    vals = []
    for _ in range(B):
        pick = rng.choice(studies, len(studies), replace=True)
        db = pd.concat([d[d["number"] == s] for s in pick])
        pred = lambda th, dd=db: dd["beta"].values * np.log1p(dd["g"].values * dd["weeks"].values / math.exp(th[0]))
        vals.append(math.exp(ml_fit(pred, db["y"], db["v"], [math.log(1.0)], ["log_c_S"])["theta"][0]))
    return dict(B=B, ci=[float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))], median=float(np.median(vals)))


def strength_free_beta(d):
    """Diagnostic: beta scaled by a free factor (does the RCT magnitude support the OPL shape?)."""
    pred = lambda th, dd=d: math.exp(th[1]) * dd["beta"].values * np.log1p(dd["g"].values * dd["weeks"].values / math.exp(th[0]))
    f = ml_fit(pred, d["y"], d["v"], [math.log(0.5), 0.0], ["log_c_S", "log_beta_scale"])
    return dict(c_S=math.exp(f["theta"][0]), beta_scale=math.exp(f["theta"][1]), m2ll=f["m2ll"])


def strength_checks(c_S: float, beta: float) -> dict:
    """S-V1 Steele fit20: 1 set to failure / exercise / week (V = 1, >= 80 % load class), 52 weeks.
    S-V2 Currier: 1 vs 3 sets per week for 10 weeks (moderate load), ratio of the gains."""
    g1 = fp.W_LOAD_HIGH * float(fp.f_s(1.0))
    gain = math.exp(beta * math.log1p(g1 * 52 / c_S)) - 1
    one = beta * math.log1p(float(fp.f_s(1.0)) * 10 / c_S)
    three = beta * math.log1p(float(fp.f_s(3.0)) * 10 / c_S)
    return dict(S_V1=dict(model_gain_1y=gain, printed=STEELE_FIT20, window=[0.25, 0.60], passes=0.25 <= gain <= 0.60, beta=beta),
                S_V2=dict(ratio=one / three, window=[0.6, 0.85], passes=0.6 <= one / three <= 0.85))


# ------------------------------------------------------------------ E3 hypertrophy shape
def Phi(x, c, shape):
    x = np.asarray(x, float)
    if shape == "loglin":
        return c * np.log1p(x / c)
    if shape == "exp":
        return c * (1 - np.exp(-x / c))
    return x


def hyp_data(R_nf: float):
    d = pelland("Hypertrophy")
    d = d[(d["hyp.whole.or.fiber"] == "whole") & (d["nutrition.controlled.surplus?"] != "Yes") & (d["nutrition.controlled.deficit?"] != "Yes")].copy()
    fl = d["failure.nonfailure.mixed.fractional"].astype(str)
    pct = d["percentage.failure.fractional"].fillna(50.0) / 100.0
    d["rir"] = np.where(fl == "failure", 0.0, np.where(fl == "nonfailure", R_nf, (1 - pct) * R_nf))
    d["g"] = np.exp(B_R * d["rir"]) * fp.f_h(d["sets.week.fractional"].values)
    return d


def fit_hyp(d, shape):
    if shape == "linear":
        pred = lambda th, dd=d: math.exp(th[0]) * Phi(dd["g"].values * dd["weeks"].values, 1.0, "linear")
        f = ml_fit(pred, d["y"], d["v"], [math.log(0.005)], ["log_theta"])
        return dict(shape=shape, theta=math.exp(f["theta"][0]), c_M=None, tau2=f["tau2"], m2ll=f["m2ll"], aic=f["m2ll"] + 2 * 2)
    pred = lambda th, dd=d: math.exp(th[0]) * Phi(dd["g"].values * dd["weeks"].values, math.exp(th[1]), shape)
    f = ml_fit(pred, d["y"], d["v"], [math.log(0.005), math.log(20.0)], ["log_theta", "log_c_M"])
    ci = profile_ci(f, 1, f["theta"][1] - 5, f["theta"][1] + 5)
    return dict(shape=shape, theta=math.exp(f["theta"][0]), c_M=math.exp(f["theta"][1]),
                ci=[math.exp(ci["lo"]), math.exp(ci["hi"])] if ci["lo"] is not None else None, bounded=ci["bounded"],
                tau2=f["tau2"], m2ll=f["m2ll"], aic=f["m2ll"] + 2 * 3)


def roberts_check(c_M, shape, g_ref, g_range):
    obs = {w: math.log1p(v / 100.0) for w, v in fs.ROBERTS.items()}
    out = {}
    for lab, g in (("median", g_ref), ("q25", g_range[0]), ("q75", g_range[1])):
        r = {w: float(Phi(g * w, c_M, shape) / Phi(g * 10, c_M, shape)) for w in obs}
        err = {w: r[w] / (obs[w] / obs[10]) - 1 for w in obs if w != 10}
        out[lab] = dict(g=g, ratio_model=r, ratio_obs={w: obs[w] / obs[10] for w in obs}, rel_err=err,
                        passes=all(abs(e) <= 0.25 for e in err.values()))
    return out


# ------------------------------------------------------------------ E3 whole-body level (full ODE) and protein
def benito_dM(shape, c_M, kappa, g_B, weeks, intake_matches=True, fP=1.0):
    """Total SMM change of the Benito reference person (R1 REF) under a constant unnormalised dose g_B (R2 form)."""
    ref = fs.REF
    m, M0, EI_b, delta = fs.reference(shape, c_M, kappa, ref)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    n = int(math.ceil(max(weeks) * 7))
    Ms = [x[fp.I_M]]
    minutes = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
    for day in range(n):
        train = (day % 7) in ref["sessions"]
        bw = float(fp.body_weight(x[0], x[1], x[2], x[3]))
        E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
        EI = EI_b + (E_ex if intake_matches else 0.0)
        u = dict(EI=EI, CI=ref["carb_share"] * EI, E_ex=E_ex, g=np.zeros(3), gM=g_B, fP=fP, delta=delta)
        x, _ = fp.step_day(m, x, u, day)
        Ms.append(x[fp.I_M])
    out = {}
    for w in weeks:
        t = w * 7.0
        lo = int(math.floor(t))
        out[w] = float(Ms[lo] + (Ms[min(lo + 1, n)] - Ms[lo]) * (t - lo) - Ms[0])
    return out


def fit_kappa(shape, c_M, g_B, target, intake_matches=True):
    def f(k):
        try:
            return benito_dM(shape, c_M, k, g_B, (BENITO["week"],), intake_matches)[BENITO["week"]] - target
        except fp.StateError:                 # fat mass exhausted: far above any target
            return 10.0
    return brentq(f, 1e-6, 100.0, xtol=1e-12, rtol=1e-12)


def H_integral(kappa, c_M, g, weeks, shape):
    """Accretion integral at constant dose (kg): 7 kappa Phi(g w; c_M)."""
    return 7.0 * kappa * float(Phi(g * weeks, c_M, shape))


def alpha_from_morton(kappa, c_M, g, shape, dFFM, P_cal=P_CAL):
    base = H_integral(kappa, c_M, g, MORTON["weeks"], shape)
    dP = min(MORTON["P_supp"], P_STAR) - min(P_cal, P_STAR)
    return math.log1p(dFFM / base) / dP, base


# ------------------------------------------------------------------ E5 pi_0 exercise selection (GymStreak)
def gymstreak_selection() -> dict:
    q1 = pd.read_csv(os.path.join(GYM, "q1_sets_per_muscle_week.csv")).set_index("muscle")
    tot = pd.read_csv(os.path.join(GYM, "q1_active_weeks_summary.csv")).iloc[0]
    sets_pmf = {2: 0.057, 3: 0.519, 4: 0.367, 5: 0.057}
    mean_sets = sum(k * v for k, v in sets_pmf.items())
    target_ex_per_session = float(tot["median_total_working_sets"]) / float(tot["median_sessions"]) / mean_sets
    import behaviour_v2 as bv
    pool = [e for e, v in bv.EXERCISES.items() if v["role"] != "direct"]
    acc = lambda m: sum(1 for e in pool if e in m)
    groups = dict(chest=(0, ("incline_dumbbell_press", "machine_chest_press")),
                  quadriceps=(1, ("leg_press", "leg_extension")),
                  hamstrings=(2, ("romanian_deadlift", "leg_curl")),
                  lower_back=(2, ("romanian_deadlift",)))
    tgt = {g: float(q1.loc[g, "share_weeks_trained"]) for g in groups}

    def model(th):
        p = 1 / (1 + np.exp(-np.asarray(th)))
        pl, a = p[:3], p[3]
        sh = {g: 1 - (1 - pl[i]) * (1 - a) ** len(ex) for g, (i, ex) in groups.items()}
        n_ex = pl.sum() + a * len(pool)
        return sh, n_ex, pl, a

    def loss(th):
        sh, n_ex, _, _ = model(th)
        return sum((sh[g] - tgt[g]) ** 2 for g in groups) + ((n_ex - target_ex_per_session) / len(pool)) ** 2
    r = minimize(loss, np.zeros(4), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=20000))
    sh, n_ex, pl, a = model(r.x)
    return dict(p_do_lift=[float(v) for v in pl], accessory_share=float(a), fitted_share=sh, target_share=tgt,
                ex_per_session_model=float(n_ex), ex_per_session_target=target_ex_per_session, pool_size=len(pool),
                loss=float(r.fun), note="GymStreak user-weeks (app users, any country) -> Korean generated persons (transfer); "
                "exercise choice is a fixed person trait in pi_0, so 'share of weeks trained' = probability that the person has any "
                "exercise of the group")


# ------------------------------------------------------------------ main
def main():
    out = dict(schema="fg_reset_001.r2", prereg="docs/fg_reset_001_r2_prereg.md")
    rob = robinson_rir()
    out["robinson_rir"] = rob
    R_nf = rob["R_nf"]

    # E2 strength
    ds = strength_data()
    st = fit_strength(ds)
    st["by_status"] = {s: fit_strength(ds[ds["train.status"] == s]) for s in ("untrained", "trained")}
    st["free_beta_diagnostic"] = strength_free_beta(ds)
    st["cluster_bootstrap"] = strength_cluster_bootstrap(ds)
    st["r_imputed"], st["cv_imputed"] = ds.attrs["r_imputed"], ds.attrs["cv_imputed"]
    beta_ref = float(np.median(ds["beta"]))
    st["beta_median_arms"] = beta_ref
    st["checks"] = strength_checks(st["c_S"], beta_ref)
    st["checks_by_status"] = {s: strength_checks(v["c_S"], beta_ref) for s, v in st["by_status"].items()}
    c_opl = float(np.median(ds["c_opl"]))
    x = st["c_S"] / c_opl
    st["implied_V_ref"] = dict(f_s_Vref=x, V_ref=x / (1 - x) if x < 1 else None, c_opl_week=c_opl,
                               note="f_s(V_ref) = c_S / c_OPL: OPL competitors' effective dose per calendar week (reported only)")
    out["strength"] = st

    # E3 hypertrophy shape (local)
    dh = hyp_data(R_nf)
    shapes = {s: fit_hyp(dh, s) for s in ("loglin", "exp", "linear")}
    aics = {s: v["aic"] for s, v in shapes.items()}
    best = min(("loglin", "exp"), key=lambda s: aics[s])
    g_med = float(np.median(dh["g"]))
    g_iqr = (float(np.quantile(dh["g"], 0.25)), float(np.quantile(dh["g"], 0.75)))
    hv = {s: roberts_check(shapes[s]["c_M"], s, g_med, g_iqr) for s in ("loglin", "exp")}
    out["hypertrophy_shape"] = dict(k_arms=int(len(dh)), k_studies=int(dh["number"].nunique()), fits=shapes, aic=aics, selected=best,
                                    kept_as_scenario=[s for s in ("loglin", "exp") if aics[s] - aics[best] < 2 and s != best],
                                    g_median=g_med, g_iqr=g_iqr, weeks_range=[float(dh["weeks"].min()), float(dh["weeks"].max())],
                                    H_V1=hv, R_nf=R_nf)

    # E3 whole-body level and protein
    lev = {}
    for s in ("loglin", "exp"):
        c_M = shapes[s]["c_M"]
        k = fit_kappa(s, c_M, g_med, BENITO["target_kg"])
        row = dict(kappa=k, kappa_ci=[fit_kappa(s, c_M, g_med, BENITO["ci"][0]), fit_kappa(s, c_M, g_med, BENITO["ci"][1])],
                   kappa_dose_range=[fit_kappa(s, c_M, g, BENITO["target_kg"]) for g in g_iqr],
                   kappa_uncompensated_intake=fit_kappa(s, c_M, g_med, BENITO["target_kg"], intake_matches=False))
        a, base = alpha_from_morton(k, c_M, g_med, s, MORTON["dFFM"])
        row["alpha_P"] = a
        row["alpha_P_ci"] = [alpha_from_morton(k, c_M, g_med, s, v)[0] for v in MORTON["ci"]]
        row["alpha_P_Pcal_range"] = [alpha_from_morton(k, c_M, g_med, s, MORTON["dFFM"], pc)[0] for pc in P_CAL_RANGE]
        row["morton_training_dM_13wk"] = base
        traj = benito_dM(s, c_M, k, g_med, (10.5, 16, 26, 52, 78))
        row["benito_person_trajectory_kg"] = traj
        row["abe2003_16wk_comparison"] = dict(model=traj[16], observed=4.2, note="MRI, n = 3, comparison only")
        lev[s] = row
    out["smm_level"] = dict(P_cal=P_CAL, P_cal_range=P_CAL_RANGE, g_B=g_med, by_shape=lev)
    sel = shapes[best]
    ends = {}
    for lab, cm in zip(("lo", "hi"), sel["ci"]):
        k = fit_kappa(best, cm, g_med, BENITO["target_kg"])
        ends[lab] = dict(c_M=cm, kappa=k, alpha_P=alpha_from_morton(k, cm, g_med, best, MORTON["dFFM"])[0],
                         H_V1=roberts_check(cm, best, g_med, g_iqr)["median"]["passes"])
    out["smm_level"]["c_M_ci_ends"] = ends
    lv = lev[best]
    sc = st["checks"]
    out["reference"] = dict(
        c_S=dict(value=st["c_S"], unit="dose-weeks", status="calibrated", ci_profile=st["ci"], ci_cluster=st["cluster_bootstrap"]["ci"],
                 scenarios=dict(untrained=st["by_status"]["untrained"]["c_S"], trained=st["by_status"]["trained"]["c_S"])),
        beta_j=dict(status="fitted (OPL) / transfer", note="OPL fixed effects per person (existing)"),
        w_L=dict(value=[fp.W_LOAD_LOW, 1.0, fp.W_LOAD_HIGH], status="transfer", note="Lopez 2021 + Currier anchor (existing)"),
        b_R=dict(value=B_R, status="fitted", note="Robinson 2024 OSF local WLS (existing)"),
        smm_shape=dict(value=best, status="fitted", aic=aics),
        c_M=dict(value=sel["c_M"], unit="dose-weeks", status="fitted", ci=sel["ci"]),
        kappa=dict(value=lv["kappa"], unit="kg/day per unit dose", status="calibrated", ci_benito=lv["kappa_ci"], range_dose=lv["kappa_dose_range"]),
        alpha_P=dict(value=lv["alpha_P"], unit="per g/kg/d", status="calibrated", ci=lv["alpha_P_ci"], range_P_cal=lv["alpha_P_Pcal_range"]),
        P_cal=dict(value=P_CAL, unit="g/kg/d", status="transfer", range=P_CAL_RANGE),
        R_nf=dict(value=R_nf, unit="RIR", status="fitted", iqr=rob["R_nf_iqr"]),
        checks=dict(S_V1=sc["S_V1"]["passes"], S_V2=sc["S_V2"]["passes"], H_V1=hv[best]["median"]["passes"],
                    C_alpha=bool(lv["alpha_P_ci"][0] > 0)))

    # E5 pi_0
    out["pi0"] = dict(exercise_selection=gymstreak_selection(),
                      rir_target=dict(value=int(round(rob["all_median"])), median=rob["all_median"], iqr=rob["all_iqr"],
                                      range_int=[int(math.floor(rob["all_iqr"][0])), int(math.ceil(rob["all_iqr"][1]))]),
                      caffeine_day_sd=dict(value=0.0, status="removed", note="no source; not a fixed variable; single-day template kept"))
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps(dict(strength={k: r["strength"][k] for k in ("c_S", "ci", "tau2", "k_arms", "implied_V_ref", "checks")},
                          by_status={k: (v["c_S"], v["ci"]) for k, v in r["strength"]["by_status"].items()},
                          free=r["strength"]["free_beta_diagnostic"],
                          hyp={s: (v["theta"], v.get("c_M"), v.get("ci"), v["aic"]) for s, v in r["hypertrophy_shape"]["fits"].items()},
                          sel=r["hypertrophy_shape"]["selected"], g=(r["hypertrophy_shape"]["g_median"], r["hypertrophy_shape"]["g_iqr"]),
                          HV1={s: {k: (v["passes"], {w: round(e, 3) for w, e in v["rel_err"].items()}) for k, v in h.items()} for s, h in r["hypertrophy_shape"]["H_V1"].items()},
                          level={s: {k: v for k, v in d.items() if k != "benito_person_trajectory_kg"} for s, d in r["smm_level"]["by_shape"].items()},
                          traj={s: d["benito_person_trajectory_kg"] for s, d in r["smm_level"]["by_shape"].items()},
                          pi0=r["pi0"], rob=r["robinson_rir"]), indent=1, default=str))
