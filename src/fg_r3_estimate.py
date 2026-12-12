"""FG-RESET-001-R3 estimation (docs/fg_reset_001_r3_prereg.md). Output: calibration/fg_r3_estimates.json.

  R3-1  psi_A        Monte Carlo reproduction of the Analytics (feedback) effect on executed sessions/week
  R3-2  J_sessions   Gavanda 2025 threshold shares re-read with the existing Beta execution model
  R3-3/4/5           sleep, caffeine, decision decomposition (status review)
  R3-6  J_E          CALERIE 2 achieved / prescribed CR (DLW intake balance), WLS; ODE weight consistency check
  R3-7  J_P          PROMISS between-group protein difference / target gap; energy coupling
  R3-8  alpha_P      Morton 2018 Delta FFM reproduced on the full 13-state ODE (FFM = W - FM), both arms
  R3-9  selection    GymStreak repertoire (user shares) + per-session inclusion q, accessory share
Literature values are written here with their source; no restricted data are read (unrestricted demo population only).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import betabinom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_estimate as r2  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import fg_reset_smm_shape as fs  # noqa: E402
import p3_005_params as pp  # noqa: E402
from energy_baseline import faucon_ecf  # noqa: E402
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal, body_weight  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r3_estimates.json")
SEED = 20261209

# ------------------------------------------------------------------ literature values (source in each entry)
KRUKOWSKI = dict(d=0.29, ci=(0.16, 0.43), sd_sessions=2.0, src="Krukowski 2024 correction (PMC10885474); SD 2.0 from Suzuki 2025")
SUZUKI = dict(fb=3.2, nf=2.2, sd=2.0, n=(33, 33), src="Suzuki 2025 Healthcare 13:2069, sessions/week (Discussion)")
GAVANDA = dict(app=(39, 48), pdf=(25, 47), sessions=30, threshold=26, per_week=3.0,
               src="Gavanda 2025 JSCR 39:1129; share of participants meeting the >85 % session-completion criterion")
CALERIE = dict(target=25.0, cr=[(19.5, 0.8, "months 0-6"), (9.1, 0.7, "months 6-24")], al_year1=(1.3, 1.1), overall=(11.7, 0.7),
               weight_pct={6: -9.9, 12: -11.5, 24: -10.4}, tdee_kcal=2467.0, age=38.0, bmi=25.1, female_share=0.697,
               src="Ravussin 2015 J Gerontol A 70:1097 (PMC4841173); %CR by DLW intake balance")
BERRY = dict(md=-181.71, ci=(-304.72, -58.70), weight_md=-2.87, src="Berry 2021 Obes Rev 22:e13306 abstract (self-reported intake)")
PROMISS = dict(base=0.84, target=1.2, diff=0.40, ci=(0.30, 0.50), dE_kcal=115.3, dE_ci=(6.9, 223.6), dP_g=29.2, reach=(0.58, 0.10),
               src="Grasso 2022 Eur J Nutr 61:4015 (PROMISS Dutch subset, n 124; 24-h recalls + 3-day diaries; g/kg aBW/d)")
MORTON = dict(dFFM=0.30, ci=(0.09, 0.52), weeks=13.0, P_ctrl=1.4, P_supp=1.8, b=1.62, b_ci=(1.03, 2.20),
              src="Morton 2018 BJSM 52:376; arm intakes are the R2 transfers")
JITAI = dict(J=28 / 30, src="JITAI 2024 JMIR e49669: 28 min mean over 7 days after a 30-min item")
TASALI = dict(tst_gain_h=1.2, ci=(1.0, 1.4), tib_target_h=8.5, tst_hab_h=5.9, dEI=-270.4,
              src="Tasali 2022 JAMA Intern Med 182:365 (2 weeks, adults 21-40, BMI 25-29.9, sleep < 6.5 h)")
KNERR = dict(base=565.0, post=233.0, src="Knerr 2026 (motivated reducers with symptoms)")
GYM = r2.GYM


# ------------------------------------------------------------------ R3-1 psi_A
def dN_obs() -> dict:
    k_mu = KRUKOWSKI["d"] * KRUKOWSKI["sd_sessions"]
    k_se = (KRUKOWSKI["ci"][1] - KRUKOWSKI["ci"][0]) / (2 * 1.959964) * KRUKOWSKI["sd_sessions"]
    s_mu = SUZUKI["fb"] - SUZUKI["nf"]
    s_se = math.sqrt(SUZUKI["sd"] ** 2 / SUZUKI["n"][0] + SUZUKI["sd"] ** 2 / SUZUKI["n"][1])
    w = np.array([1 / k_se ** 2, 1 / s_se ** 2])
    mu = float((w * [k_mu, s_mu]).sum() / w.sum())
    return dict(krukowski=(k_mu, k_se), suzuki=(s_mu, s_se), pooled=mu, pooled_se=float(1 / math.sqrt(w.sum())),
                Q=float((w * (np.array([k_mu, s_mu]) - mu) ** 2).sum()))


_TRAITS = {}


def mc_traits(n: int, pi0: dict):
    key = (n, tuple(sorted((k, str(v)) for k, v in pi0.items())))
    if key not in _TRAITS:
        import fg_reset_checks as fc
        pop, _, _ = fc.population(n)
        bp = fe._bp_v2(pi0)
        out = []
        for i in range(n):
            crn = bv.CRN(SEED, i)
            tr = bv.make_traits(pop.iloc[i].to_dict(), crn, bp)
            out.append((tr, crn))
        _TRAITS[key] = (out, bp)
    return _TRAITS[key]


def sessions_mc(psi: float | None, rule: str, n: int = 300, weeks: int = 26, pi0: dict | None = None) -> float:
    """Mean executed sessions/week over weeks 1..weeks-1 (week 0 has no Analytics). psi None = no Analytics."""
    people, bp = mc_traits(n, pi0 or {})
    tot, cnt = 0.0, 0
    for tr, crn in people:
        hist = []                                   # executed session day indices
        for week in range(weeks):
            pb = bv.base_plan(tr, week, crn, bp)
            plan = pb
            if psi is not None and week > 0:
                nw = max(1, min(4, week))
                s4 = sum(1 for d in hist if d >= week * 7 - 28) / nw
                I = dict(status="valid", sessions_4wk_mean=s4, sleep_mean_h=None)
                plan = bv.self_plan(pb, I, tr, week, crn, bv.BehaviourParamsV2(psi_A=psi, pi_A_rule=rule))
            ex = [week * 7 + d for d in plan.train_days if crn.u("exec", week * 7 + d) < tr.p_exec]
            hist.extend(ex)
            if week > 0:
                tot += len(ex)
                cnt += 1
    return tot / cnt


def fit_psi(rule: str, target: float, n: int = 300) -> dict:
    base = sessions_mc(None, rule, n)
    f = lambda p: sessions_mc(p, rule, n) - base
    at1 = f(1.0)
    grid = {round(p, 2): f(p) for p in (0.0, 0.25, 0.5, 0.58, 0.75, 1.0)}
    if at1 < target:
        return dict(rule=rule, psi=None, dN_at_psi1=at1, grid=grid, reproducible=False, base_sessions=base)
    psi = brentq(lambda p: f(p) - target, 0.0, 1.0, xtol=1e-4)
    return dict(rule=rule, psi=psi, dN_at_psi1=at1, grid=grid, reproducible=True, base_sessions=base)


# ------------------------------------------------------------------ R3-2 J_sessions (Gavanda)
def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def m_from_share(share: float, kappa: float) -> float:
    G = GAVANDA
    f = lambda m: betabinom.sf(G["threshold"] - 1, G["sessions"], m * kappa, (1 - m) * kappa) - share
    return brentq(f, 1e-6, 1 - 1e-6)


def j_sessions() -> dict:
    kap = pp.P_EXEC_KAPPA
    G = GAVANDA
    sa, sp = G["app"][0] / G["app"][1], G["pdf"][0] / G["pdf"][1]

    def J(sa_, sp_):
        ma, mp = m_from_share(sa_, kap), m_from_share(sp_, kap)
        d = G["per_week"] * (ma - mp)
        return d / (G["per_week"] * (1 - mp)), ma, mp, d
    j, ma, mp, d = J(sa, sp)
    lo_a, hi_a = wilson(*G["app"])
    lo_p, hi_p = wilson(*G["pdf"])
    rng = [J(lo_a, hi_p)[0], J(hi_a, lo_p)[0]]
    r2_val = (0.812 - 0.522) * 3 / (3 - 0.522 * 3)
    return dict(J=j, range=rng, m_app=ma, m_pdf=mp, d_sessions_per_week=d, kappa_cox=kap, R2_value=r2_val,
                note="P(>= 26 of 30 | m) under p ~ Beta(m kappa_Cox, (1-m) kappa_Cox); J = d / (3 - 3 m_pdf); "
                     "transfer: app-delivered programme vs self-guided plan -> Guidance vs own plan")


# ------------------------------------------------------------------ R3-6 J_E (CALERIE) and ODE consistency
def j_energy() -> dict:
    C = CALERIE
    al = C["al_year1"][0]
    y = np.array([c[0] - al for c in C["cr"]]) / C["target"]
    se = np.array([math.hypot(c[1], C["al_year1"][1]) for c in C["cr"]]) / C["target"]
    w = 1 / se ** 2
    J = float((w * y).sum() / w.sum())
    se_J = float(1 / math.sqrt(w.sum()))
    chi2 = float((w * (y - J) ** 2).sum())
    return dict(J=J, se=se_J, ci=[J - 1.96 * se_J, J + 1.96 * se_J], per_period={c[2]: float(v) for c, v in zip(C["cr"], y)},
                structural_range=[float(y.min()), float(y.max())], chi2_df1=chi2, overall_2y=(C["overall"][0] - al / 2) / C["target"],
                hall_check=calerie_weight_check(), berry_crosscheck=BERRY,
                note="one constant J cannot reproduce the decline (chi2 with 1 df); no decline variable is added")


def calerie_weight_check() -> dict:
    C = CALERIE
    res = {}
    for male in (True, False):
        h = 1.77 if male else 1.64
        bw = C["bmi"] * h * h
        ff = 0.22 if male else 0.33                     # body-fat fraction of non-obese adults: CALERIE baseline (Ravussin 2015 Table 1 not read) -> stated assumption
        rmr = mifflin_rmr_kcal(male, bw, h * 100, C["age"]) * KCAL
        EI_b = C["tdee_kcal"] * KCAL * (rmr / (mifflin_rmr_kcal(True, 25.1 * 1.77 ** 2, 177, 38) * KCAL * 0.3 + mifflin_rmr_kcal(False, 25.1 * 1.64 ** 2, 164, 38) * KCAL * 0.7))
        delta = delta_from_pal(EI_b / rmr, rmr, bw)
        ecf = float(faucon_ecf(male, bw, h * 100, C["age"]))
        base = make_baseline(F0=ff * bw, G0=0.5, ECF0=ecf, BW0=bw, EI_b=EI_b, CI_b=0.5 * EI_b, delta=delta, p=HallParams())
        m = fp.ModelR(base=base, beta=[0.05] * 3, c=[26.0] * 3, r_M=0.5, smm_shape="loglin", smm_par=1.0, k_M=0.0)
        x = m.x0(np.array([60.0, 80.0, 100.0]), 0.5 * base.L0)
        W0 = float(body_weight(x[0], x[1], x[2], x[3]))
        out = {}
        for day in range(730):
            cr = (C["cr"][0][0] if day < 182 else C["cr"][1][0]) / 100.0
            u = dict(EI=EI_b * (1 - cr), CI=0.5 * EI_b * (1 - cr), E_ex=0.0, g=np.zeros(3), gM=0.0, fP=1.0, delta=delta)
            x, _ = fp.step_day(m, x, u, day)
            for mo, d in ((6, 182), (12, 365), (24, 730)):
                if day + 1 == d:
                    out[mo] = 100 * (float(body_weight(x[0], x[1], x[2], x[3])) - W0) / W0
        res["male" if male else "female"] = out
    fsh = C["female_share"]
    mix = {mo: fsh * res["female"][mo] + (1 - fsh) * res["male"][mo] for mo in (6, 12, 24)}
    return dict(model_pct=mix, observed_pct=C["weight_pct"], by_sex=res,
                note="consistency of the energy path with the achieved %CR (calibration data reused; not validation); "
                     "baseline fat fractions are stated assumptions")


# ------------------------------------------------------------------ R3-7 J_P
def j_protein() -> dict:
    P = PROMISS
    gap = P["target"] - P["base"]
    raw = P["diff"] / gap
    return dict(J=min(1.0, raw), J_unconstrained=raw, ci=[min(1.0, P["ci"][0] / gap), min(1.0, P["ci"][1] / gap)], gap=gap,
                energy=dict(dE_kcal=P["dE_kcal"], ci=P["dE_ci"], protein_energy_kcal=4 * P["dP_g"],
                            rule="additive (protein energy added; C and F unchanged)", scenario="isocaloric (R2: fat reduced)"),
                reached_target=P["reach"], note="target '>= 1.2': the observed mean difference exceeds the gap (overshoot); "
                "J is bounded at 1. Population: older adults with low habitual intake, face-to-face dietitian advice (transfer)")


# ------------------------------------------------------------------ R3-8 alpha_P on the full ODE
def f_P(P, a, b, P_cal):
    return math.exp(a * (min(P, b) - min(P_cal, b)))


def morton_arms(alpha, kappa, c_M, g, shape, Pc=None, Ps=None, b=None, energy="additive", P_cal=None, weeks=None):
    Mo = MORTON
    Pc, Ps, b = Pc or Mo["P_ctrl"], Ps or Mo["P_supp"], b or Mo["b"]
    P_cal = P_cal if P_cal is not None else r2.P_CAL
    ref = fs.REF
    n = int(round((weeks or Mo["weeks"]) * 7))
    out = {}
    for arm, P in (("ctrl", Pc), ("supp", Ps)):
        m, M0, EI_b, delta = fs.reference(shape, c_M, kappa, ref)
        x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
        o0 = fp.outcomes(m, x)
        minutes = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
        fpv = f_P(P, alpha, b, P_cal)
        res_max = 0.0
        for day in range(n):
            train = (day % 7) in ref["sessions"]
            bw = float(fp.body_weight(x[0], x[1], x[2], x[3]))
            E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
            extra = (P - Pc) * ref["bw"] * 4.0 * KCAL if (energy == "additive" and arm == "supp") else 0.0
            EI = EI_b + E_ex + extra
            u = dict(EI=EI, CI=ref["carb_share"] * EI_b, E_ex=E_ex, g=np.zeros(3), gM=g, fP=fpv, delta=delta)
            x, dg = fp.step_day(m, x, u, day)
            res_max = max(res_max, abs(dg["energy_residual"]))
        o = fp.outcomes(m, x)
        out[arm] = dict(dFFM=o["FFM"] - o0["FFM"], dSMM=o["SMM"] - o0["SMM"], dFM=o["FM"] - o0["FM"], dW=o["W"] - o0["W"], fP=fpv,
                        max_energy_residual=res_max)
    out["d"] = out["supp"]["dFFM"] - out["ctrl"]["dFFM"]
    return out


def fit_alpha(kappa, c_M, g, shape, target=None, **kw):
    target = MORTON["dFFM"] if target is None else target
    def f(a):
        try:
            return morton_arms(a, kappa, c_M, g, shape, **kw)["d"] - target
        except fp.StateError:                        # M > L or out of domain: far above any target
            return 10.0
    f0 = f(0.0)
    if f0 >= 0:                                     # energy path alone reaches the target: alpha at its lower bound 0
        return dict(alpha=0.0, d_at_0=f0 + target, identifiable=False, reason="boundary: d(alpha = 0) >= target")
    hi = 1.0
    while f(hi) < 0 and hi < 200:
        hi *= 2
    if f(hi) < 0:
        return dict(alpha=None, d_at_0=f0 + target, identifiable=False, reason="target not reached (protein range above b is flat)")
    return dict(alpha=brentq(f, 0.0, hi, xtol=1e-7), d_at_0=f0 + target, identifiable=True)


def alpha_block() -> dict:
    est = json.load(open(fe.R2_EST))
    ref = est["reference"]
    shape, c_M, kappa = ref["smm_shape"]["value"], ref["c_M"]["value"], ref["kappa"]["value"]
    g = est["smm_level"]["g_B"]
    # Reference: energy-matched comparison (isocaloric placebo). Deviation from the prereg (additive reference), recorded:
    # with the supplement's protein energy added, the energy path alone gives d(alpha=0) >= 0.30 (boundary alpha = 0); Morton's
    # comparators were 'non-supplemented or placebo' (energy matching per trial not extracted) -> both ends are reported.
    E = "isocaloric"
    main = fit_alpha(kappa, c_M, g, shape, energy=E)
    a = main["alpha"]
    arms = morton_arms(a, kappa, c_M, g, shape, energy=E)
    out = dict(reference=main, reference_energy=E, arms_at_alpha=arms, R2_value=ref["alpha_P"]["value"],
               R2_method="H integral only (no FFM / energy terms)")
    out["additive_supplement_energy"] = fit_alpha(kappa, c_M, g, shape, energy="additive")
    out["energy_only_d_at_alpha0"] = dict(additive=morton_arms(0.0, kappa, c_M, g, shape)["d"],
                                          isocaloric=morton_arms(0.0, kappa, c_M, g, shape, energy="isocaloric")["d"])
    out["ci_dFFM"] = [fit_alpha(kappa, c_M, g, shape, target=t, energy=E)["alpha"] for t in MORTON["ci"]]
    out["breakpoint"] = {str(b): fit_alpha(kappa, c_M, g, shape, b=b, energy=E) for b in (1.03, 1.4, 1.5, 1.62, 1.8, 2.2)}
    out["control_intake"] = {str(pc): fit_alpha(kappa, c_M, g, shape, Pc=pc, Ps=pc + 0.4, energy=E) for pc in (1.2, 1.4, 1.6)}
    out["R2_instability_cause"] = {str(pc): fit_alpha(kappa, c_M, g, shape, Pc=pc, Ps=MORTON["P_supp"], P_cal=pc, energy=E) for pc in (1.2, 1.4, 1.6)}
    ends = est["smm_level"]["c_M_ci_ends"]
    out["joint_c_M_kappa"] = {lab: dict(c_M=e["c_M"], kappa=e["kappa"], **fit_alpha(e["kappa"], e["c_M"], g, shape, energy=E)) for lab, e in ends.items()}
    kc = ref["kappa"]["ci_benito"]
    out["kappa_benito_ends"] = {str(k): fit_alpha(k, c_M, g, shape, energy=E) for k in kc}
    out["note"] = ("FFM = W - FM from the full 13-state ODE in both arms (lean tissue energy cost, glycogen, water, ECF); "
                   "P_cal (Benito protein) only normalises f_P = 1 at the kappa calibration; alpha is identified by Morton's arm intakes")
    return out


# ------------------------------------------------------------------ R3-9 exercise selection
def selection() -> dict:
    b2 = pd.read_csv(os.path.join(GYM, "q2_rep_percentiles.csv")).set_index("scope")
    users_w = float(b2.loc["all weighted exercises", "n_users"])
    p_lift = [float(b2.loc[n, "n_users"]) / users_w for n in ("Barbell Bench Press", "Barbell Squat", "Barbell Deadlift")]
    q1 = pd.read_csv(os.path.join(GYM, "q1_sets_per_muscle_week.csv")).set_index("muscle")
    tot = pd.read_csv(os.path.join(GYM, "q1_active_weeks_summary.csv")).iloc[0]
    fq = pd.read_csv(os.path.join(GYM, "q5_weekly_frequency.csv"))
    nk = np.array([1, 2, 3, 4, 5, 6, 7], float)
    pk = fq["share"].to_numpy(float)
    pk = pk / pk.sum()
    q4 = pd.read_csv(os.path.join(GYM, "q4_sets_per_exercise.csv")).iloc[0]
    sets_pmf = {2: 0.057, 3: 0.519, 4: 0.367, 5: 0.057}               # R2 / p3_005 GymStreak q4 pmf
    mean_sets = sum(k * v for k, v in sets_pmf.items())
    target_ex = float(tot["median_total_working_sets"]) / float(tot["median_sessions"]) / mean_sets
    pool = [e for e, v in bv.EXERCISES.items() if v["role"] != "direct"]
    groups = dict(chest=(0, ("incline_dumbbell_press", "machine_chest_press")), quadriceps=(1, ("leg_press", "leg_extension")),
                  hamstrings=(2, ("romanian_deadlift", "leg_curl")), lower_back=(2, ("romanian_deadlift",)))
    tgt = {g: float(q1.loc[g, "share_weeks_trained"]) for g in groups}

    def model(a, q):
        wk = 1 - np.power(1 - q, nk)                              # P(performed in a week | in repertoire), per sessions/week
        sh = {}
        for gname, (li, ex) in groups.items():
            r = [p_lift[li]] + [a] * len(ex)
            sh[gname] = float(np.sum(pk * (1 - np.prod([1 - ri * wk for ri in r], axis=0))))
        n_ex = q * (sum(p_lift) + a * len(pool))
        return sh, n_ex

    def loss(th):
        a, q = 1 / (1 + np.exp(-th))
        sh, n_ex = model(a, q)
        return sum((sh[g] - tgt[g]) ** 2 for g in groups)      # exercises/session not used: the model pool has no arm / abs
                                                                  # exercises, so GymStreak's 5.16 is not a comparable quantity
    best = min((minimize(loss, np.array(s), method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=20000))
                for s in ((0, 0), (2, -1), (-1, 1), (1, 1))), key=lambda r: r.fun)
    a, q = (1 / (1 + np.exp(-best.x))).tolist()
    if q > 1 - 1e-6:                                   # optimum on the boundary: every session performs the repertoire (R2 structure)
        q = 1.0
    sh, n_ex = model(a, q)
    prof = {round(qq, 2): float(minimize(lambda t: loss(np.array([t[0], math.log(qq / (1 - qq)) if qq < 1 else 30.0])), np.zeros(1),
                                         method="Nelder-Mead").fun) for qq in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.999)}
    r2sel = json.load(open(fe.R2_EST))["pi0"]["exercise_selection"]
    return dict(p_do_lift=p_lift, accessory_share=a, session_inclusion=q, fitted_share=sh, target_share=tgt, ex_per_session_model=n_ex,
                ex_per_session_target=target_ex, ex_per_session_comparable=False, q_profile_loss=prof, weekly_sessions_pmf=pk.tolist(), loss=float(best.fun), users_weighted=users_w,
                R2=dict(p_do_lift=r2sel["p_do_lift"], accessory_share=r2sel["accessory_share"], fitted_share=r2sel["fitted_share"],
                        ex_per_session_model=r2sel["ex_per_session_model"]),
                probabilities=dict(repertoire="p_do_lift / accessory_share: person-level (fixed trait)",
                                   week="1 - (1 - q)^n_week given the repertoire", session="q given the repertoire"),
                note="p_do_lift = share of GymStreak users with >= 1 logged set of the barbell lift (users' logged history; "
                     "lower-bound transfer to a 52-week repertoire); q, accessory share fitted to weekly muscle shares and exercises/session")


# ------------------------------------------------------------------ main
def main():
    out = dict(schema="fg_reset_001.r3", prereg="docs/fg_reset_001_r3_prereg.md")
    sel = selection()
    out["selection"] = sel
    obs = dN_obs()
    pi0_r3 = dict(p_do_lift=tuple(sel["p_do_lift"]), accessory_share=sel["accessory_share"])
    out["psi_A"] = dict(observed=obs,
                        R2_rule=fit_psi("deficit", obs["pooled"]),
                        R3_rule=fit_psi("any", obs["pooled"]),
                        R3_rule_bounds={k: fit_psi("any", v)["psi"] for k, v in
                                        (("lo", obs["pooled"] - 1.96 * obs["pooled_se"]), ("hi", obs["pooled"] + 1.96 * obs["pooled_se"]))},
                        R2_value=0.58, R2_method="0.29 x 2.0 used as a Bernoulli probability without a model run")
    out["J_sessions"] = j_sessions()
    out["J_energy"] = j_energy()
    out["J_protein"] = j_protein()
    out["J_sleep"] = dict(J=JITAI["J"], range=[TASALI["tst_gain_h"] / (TASALI["tib_target_h"] - TASALI["tst_hab_h"]), 1.0], tasali=TASALI,
                          status="transfer", note="JITAI app item (reference); Tasali counselling as range (gap read as TST)")
    out["J_caffeine"] = dict(J=(KNERR["base"] - KNERR["post"]) / KNERR["base"], status="transfer_upper_bound", src=KNERR["src"],
                             note="no general-population estimate found; scenario withholds it")
    out["decomposition"] = dict(reference="oba (later = accept)", scenario="oba_later_reject",
                                note="Oba 2025 full text not re-read (JMIR blocked automated access); R2 shares kept")
    out["alpha_P"] = alpha_block()
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=1, default=str)[:12000])
