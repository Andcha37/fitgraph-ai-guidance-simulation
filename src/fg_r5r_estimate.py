"""FG-RESET-001-R5 supplementary estimation against the Notion section-3 text (docs/fg_reset_001_r5_prereg_rev.md).
Output: calibration/fg_r5r_estimates.json.

  R5r-1  extraction table (study, location, n, population, randomisation, common elements, arm difference, duration, observable,
         values, measure, dropout, estimand, cohort ID, transfer)
  R5r-2/3 study-condition Monte Carlo per contrast and joint GLS of (psi_A, J_sessions):
         direct contrasts (Suzuki A - 0, own plan, 12 wk; Gavanda A - 0, prescribed 3-day plan, 10 wk) -> psi_A;
         indirect G contrasts (SMD with the model's own SD; Vetrovsky + SMARTER) -> J_sessions given psi_A;
         joint fit on all contrasts (incl. Krukowski, Van Hoye with the shared DG arm covariance) = sensitivity
  R5r-4  J_E joint GLS (CALERIE periods, SMART PDA+FB direct arm); SMART tau_A (gated off); SMARTER check
Only literature values and the unrestricted demo population are used.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r3_estimate as r3  # noqa: E402
import fg_r5_estimate as e5  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

OUT = os.path.join(fe.ROOT, "calibration", "fg_r5r_estimates.json")
Z = 1.959964
N_MC = 300

# ------------------------------------------------------------------ R5r-1 extraction table
SMART_DIRECT = dict(src="Burke 2011 Obesity 19:338, doi 10.1038/oby.2010.208, Table 2 (ITT, baseline carried forward), Table 1",
                    n=dict(PR=72, PDA=68, FB=70), energy_pct=dict(PR=(-11.9, 31.9), PDA=(-16.7, 31.7), FB=(-24.0, 22.4)),
                    fat_pct_kcal=dict(PR=(-5.5, 27.0), PDA=(-9.2, 20.7), FB=(-14.0, 25.0)), baseline_kcal_median=1970.0, female=0.848,
                    goal_kcal=dict(F=(1200.0, 1500.0), M=(1500.0, 1800.0)), months=6, retention=0.91)
GAVANDA = dict(src="Gavanda 2025 J Strength Cond Res 39:1129, doi 10.1519/JSC.0000000000005216; Methods, Table 1",
               app=r3.GAVANDA["app"], pdf=r3.GAVANDA["pdf"], sessions=30, weeks=10, per_week=3)
VH15_DIGITISED = dict(src="Van Hoye 2015 IJERPH 12:6561 Figs 3-5 (MVPA residual LS means, min/day, digitised +-0.5; no SE in figures)",
                      fig3=dict(MIG=(-2.3, -0.3), PG=(-1.0, -6.3)), fig4=dict(PG=(0.2, -6.0), DG=(-1.6, -4.7)),
                      fig5=dict(DG=(1.1, -3.5), CoachG=(3.2, 9.6)), note="(baseline, post); separate two-group models")
VH18_TABLE3 = dict(src="Van Hoye 2018 BMC Public Health 18:492 Table 3", MVPA=dict(group_chi2=24.35, p_group="<0.001", group_x_time_F=1.43,
                   p_interaction=0.17), posthoc_letters_MVPA=dict(MIG="ab", PG="ac", DG="b", CoachG="c"))

EXTRACTION = [
    dict(study="Van Hoye 2015 / 2018 (one RCT, cohort VH)", location="2015 IJERPH 12:6561 doi 10.3390/ijerph120606561 Table 1, Figs 3-5, text 3.2-3.4; "
         "2018 BMC Public Health 18:492 doi 10.1186/s12889-018-5402-0 Tables 2-3", n="randomised 54/55/56/56 (MIG/PG/DG/CoachG); completers 50/53/48/56",
         population="Flemish employees 41-44 y, about 46 % men", randomised=True, common="baseline PA report + one coach meeting (all)",
         arm_difference="MIG none; PG pedometer + diary; DG SenseWear display (steps, MVPA, EE) + goals in display; CoachG = DG + 4 x 30-min coaching",
         duration="4 weeks; post = 1 week after; follow-up 3, 6, 12 months without devices", observable="MVPA min/d, steps/d, PAL, EE (SenseWear)",
         values="2018 Table 2 relative change % mean +- SD (see first-pass file); 2015 CoachG - DG post +1503 +- 324 steps; Figs digitised",
         measure="accelerometer armband", dropout="9 % at 1 y", estimand="DG - MIG: A (indirect); CoachG - DG: G (indirect)", cohort="VH",
         transfer="PA observables: SMD sensitivity only"),
    dict(study="Krukowski 2024 (+ correction)", location="IJBNPA 21:3, PMC10765525; correction 21:20; PA pool", n="10 comparisons / 6 studies",
         population="adults in self-monitoring interventions", randomised=True, common="self-monitoring in both arms",
         arm_difference="feedback provision only (device / graphical display of own data; Fanning with goal setting)", duration="2 days - 12 weeks",
         observable="PA (mixed units)", values="d 0.29 (0.16, 0.43), I2 9 %", measure="mixed", dropout="n/r", estimand="A (indirect)",
         cohort="meta-analysis (no overlap with Suzuki, Van Hoye checked against its PA list)", transfer="SMD sensitivity only"),
    dict(study="Suzuki 2025", location="Healthcare 13:2069, PMC12385635, Sections 2.3, 3", n="33 / 33 analysed", population="care-facility workers, Japan",
         randomised=True, common="video home exercise programme (squat / balance), remote monitoring", arm_difference="FB: daily e-mailed sheet "
         "visualising own record + day-8 inactivity alert; NF: none", duration="12 weeks", observable="sessions/week (from playtime)",
         values="3.2 +- 2.0 vs 2.2 +- 2.0", measure="system log", dropout="n/r beyond analysed", estimand="A (direct)", cohort="SZ", transfer="none (same unit)"),
    dict(study="Gavanda 2025", location=GAVANDA["src"], n="randomised 112; APP 48 / PDF 47 at risk; analysed 39 / 25", population="trained adults >= 1 y RT, 18-58 y",
         randomised=True, common="same 10-week 3x/week full-body programme", arm_difference="APP: videos, adherence monitoring, progress tracking, "
         "time-delayed technique feedback; PDF: programme only, logs at the end", duration="10 weeks", observable="share meeting >= 26 of 30 sessions",
         values="APP 39/48, PDF 25/47 (SUP 15/17 not used)", measure="training logs", dropout="33 (injury 5, illness 20, personal 8)",
         estimand="A on execution of a prescribed plan (direct; mixed with monitoring / technique feedback)", cohort="GV",
         transfer="R3 Beta-binomial (kappa Cox) -> sessions/week"),
    dict(study="Vetrovsky 2022", location="BJSM 56:1366, Results and Table 2", n="k 78 contrasts", population="adults", randomised=True,
         common="activity monitor self-monitoring in both arms", arm_difference="any added component (goal, counselling, app, text ...)",
         duration="median 12 weeks", observable="steps/day", values="+926 (651, 1201); Model 1 coefficients", measure="device", dropout="n/r",
         estimand="G (indirect)", cohort="meta-analysis (may contain Van Hoye 2015: VH only as sensitivity)", transfer="SMD (SD 2945, Van Hoye 2015 Table 1) sensitivity / indirect J"),
    dict(study="SMARTER 2022 / 2025 (one RCT)", location="JMIR 24:e38243; Obesity 33:478 Table 1", n="251 / 251", population="adults with overweight / obesity, USA",
         randomised=True, common="Fitbit app, tracker, scale, goals, one counselling session", arm_difference="SM+FB: up to 3 tailored messages / day",
         duration="12 months", observable="calorie-goal and PA-goal adherence %; weight", values="45.8 (21.9) vs 45.8 (19.5); 102.5 (80.5) vs 109.5 (83.4); weight -0.27 % (-1.57, 1.03)",
         measure="app records", dropout="n/r here", estimand="G", cohort="SMARTER", transfer="energy: check; PA: SMD indirect"),
    dict(study="SMART (Burke 2011 Obesity; Ambeba 2015; Conroy 2011)", location=SMART_DIRECT["src"], n="72 / 68 / 70 (PR / PDA / PDA+FB)",
         population="adults BMI 34, 85 % women, USA", randomised=True, common="standard behavioural treatment, group sessions, energy and fat goals, written feedback",
         arm_difference="PR paper; PDA software with intake shown against goals; PDA+FB + daily tailored messages", duration="6 months (24 months total)",
         observable="energy, % kcal fat (two 24-h recalls, NDSR)", values="energy % -11.9 (31.9) / -16.7 (31.7) / -24.0 (22.4); fat %kcal -5.5 / -9.2 / -14.0",
         measure="self-report", dropout="9 % at 6 months", estimand="PDA - PR: A on energy (with goals); FB - PDA: G", cohort="SMART",
         transfer="J units (% change / goal reduction)"),
    dict(study="PROMISS", location="Grasso 2022 Eur J Nutr 61:4015", n="124 (Dutch subset)", population="community older adults", randomised=True,
         common="none", arm_difference="advice: more protein within the same energy", duration="6 months", observable="protein g/d, energy kcal/d",
         values="+29.2 g/d; +115.3 kcal/d (6.9, 223.6)", measure="24-h recalls + diaries", dropout="n/r", estimand="execution of an isocaloric item",
         cohort="PROMISS", transfer="compensation c"),
    dict(study="NITE", location="Spina 2023 Sleep 46:zsad167, PMC10485571, Table 3", n="57 / 56", population="insomnia, USA", randomised=True,
         common="1 session + 2 calls", arm_difference="wearable sleep data + interpretation vs sleep education", duration="5 weeks",
         observable="Fitbit TST", values="-3.14 min (-24.6, 18.3)", measure="device", dropout="n/r here", estimand="A (sleep)", cohort="NITE", transfer="none"),
    dict(study="Chikama 2026", location="Geriatr Gerontol Int e70756 Table 3", n="80 / 74 / 75", population="older adults 78.5 y, Japan", randomised=True,
         common="monthly sleep report", arm_difference="+ 6 or 3 months nurse telephone guidance", duration="6 months", observable="AIS only",
         values="no duration", measure="questionnaire", dropout="n/r", estimand="G on insomnia score (no report-only-free arm)", cohort="CH",
         transfer="not converted (AIS is not TST)"),
]


# ------------------------------------------------------------------ study-condition Monte Carlo
def person_means(psi, weeks, prescribed=None, J=None, coast=True, n=N_MC):
    """Per-person executed sessions/week over weeks 1..weeks-1. psi None = condition 0 (no pi_A). prescribed = k -> the plan is the
    same k days for everybody and the own standard is k (prescribed programme). J -> each week one '+1 session/week' item decided
    with E[J] = J (world B)."""
    people, bp = r3.mc_traits(n, {})
    beh = None
    if J is not None:
        _, beh = fe.r4_reference(J_eff_domain=dict(sessions=float(J)))
    out = []
    for tr, crn in people:
        if prescribed:
            tr = dataclasses.replace(tr, n_plan_mean=float(prescribed))
        hist, tot = [], 0
        for week in range(weeks):
            pb = bv.base_plan(tr, week, crn, bp)
            if prescribed:
                pb = dataclasses.replace(pb, train_days=[0, 2, 4][:prescribed] if prescribed <= 3 else list(range(prescribed)))
            plan = pb
            if psi is not None and week > 0:
                s4 = sum(1 for d in hist if d >= week * 7 - 28) / max(1, min(4, week))
                plan = bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=s4, sleep_mean_h=None), tr, week, crn,
                                    bv.BehaviourParamsV2(psi_A=psi, pi_A_rule="exec_gap", pi_A_coast=coast))
            if beh is not None and week > 0:
                it = dict(item_id=f"w{week}-sessions-0", domain="sessions", target_var="sessions_per_week", direction="increase",
                          magnitude=1, unit="session", valid_days=7, constraints={})
                dec = fe.decide(it, week, crn, beh)
                if dec["J"] > 0:
                    plan = bv.apply_guidance(plan, [it], [dec], tr, crn, week, 70.0)
            pe = bv.p_exec_week(tr, plan)
            ex = [week * 7 + d for d in plan.train_days if crn.u("exec", week * 7 + d) < pe]
            hist.extend(ex)
            if week > 0:
                tot += len(ex)
        out.append(tot / (weeks - 1))
    return np.array(out)


_CACHE: dict = {}


def pm(*a, **k):
    key = (a, tuple(sorted(k.items())))
    if key not in _CACHE:
        _CACHE[key] = person_means(*a, **k)
    return _CACHE[key]


def m_suzuki(psi):
    return float(pm(psi, 12).mean() - pm(None, 12).mean())


def m_gavanda(psi):
    return float(pm(psi, 10, prescribed=3).mean() - pm(None, 10, prescribed=3).mean())


def m_G_smd(psi, J):
    A, B = pm(psi, 12), pm(psi, 12, J=J)
    return float((B.mean() - A.mean()) / A.std(ddof=1)), float(B.mean() - A.mean())


def m_A_smd(psi):
    A, O = pm(psi, 12), pm(None, 12)
    return float((A.mean() - O.mean()) / O.std(ddof=1))


# ------------------------------------------------------------------ observed contrasts
def observed() -> dict:
    s = r3.SUZUKI
    suz = (s["fb"] - s["nf"], math.sqrt(s["sd"] ** 2 / s["n"][0] + s["sd"] ** 2 / s["n"][1]))
    g = json.load(open(fe.R3_EST))["J_sessions"]
    d_g = 3 * (g["m_app"] - g["m_pdf"])
    lo, hi = (x * (3 - 3 * g["m_pdf"]) for x in g["range"])
    gav = (d_g, (hi - lo) / (2 * Z))
    vh = e5.van_hoye_contrasts()["MVPA"]["post"]
    vet_sd = e5.steps_sd()
    vet = (e5.VETROVSKY["md"] / vet_sd, (e5.VETROVSKY["ci"][1] - e5.VETROVSKY["ci"][0]) / (2 * Z) / vet_sd)
    smr = e5.smd(e5.SMARTER["pa_goal"][0], e5.SMARTER["pa_goal"][1], *e5.SMARTER["n"])
    kr = (r3.KRUKOWSKI["d"], (r3.KRUKOWSKI["ci"][1] - r3.KRUKOWSKI["ci"][0]) / (2 * Z))
    return dict(direct_sessions=dict(suzuki=suz, gavanda=gav),
                gavanda_note="d = 3 (m_app - m_pdf) from R3 Beta-binomial (P(>= 26 of 30 | m), kappa Cox); SE from the R3 range",
                indirect_A_smd=dict(krukowski=kr, van_hoye_DG_MIG=vh["DG-MIG"]),
                indirect_G_smd=dict(vetrovsky=vet, smarter_pa=smr, van_hoye_Coach_DG=vh["CoachG-DG"]),
                cov_van_hoye=-1.0 / e5.VAN_HOYE_2018["n"]["DG"],
                cov_note="DG - MIG and CoachG - DG share the DG arm: Cov(d1, d2) ~ -1/n_DG on the SMD scale")


def gls_psi(obs, grid) -> dict:
    d = obs["direct_sessions"]
    chi = {}
    for p in grid:
        chi[p] = ((m_suzuki(p) - d["suzuki"][0]) / d["suzuki"][1]) ** 2 + ((m_gavanda(p) - d["gavanda"][0]) / d["gavanda"][1]) ** 2
    best = min(chi, key=chi.get)
    ok = [p for p in grid if chi[p] <= chi[best] + Z ** 2]
    one = {}
    for k, f in (("suzuki_only", m_suzuki), ("gavanda_only", m_gavanda)):
        c = {p: ((f(p) - d[k.split("_")[0]][0]) / d[k.split("_")[0]][1]) ** 2 for p in grid}
        b = min(c, key=c.get)
        one[k] = dict(psi=b, chi2=c[b], ci=(min(q for q in grid if c[q] <= c[b] + Z ** 2), max(q for q in grid if c[q] <= c[b] + Z ** 2)))
    return dict(psi_A=best, chi2_min=chi[best], ci=(min(ok), max(ok)), chi2=chi, fitted=dict(suzuki=m_suzuki(best), gavanda=m_gavanda(best)),
                residuals=dict(suzuki=m_suzuki(best) - d["suzuki"][0], gavanda=m_gavanda(best) - d["gavanda"][0]), single_study=one,
                m_at_1=dict(suzuki=m_suzuki(1.0), gavanda=m_gavanda(1.0)))


def pool_re(est):
    return e5.pool(est)


def gls_J(obs, psi, Jgrid) -> dict:
    g = obs["indirect_G_smd"]
    ref = pool_re([g["vetrovsky"], g["smarter_pa"]])
    tgt, se = ref["random"], ref["random_se"]
    curve = {J: m_G_smd(psi, J) for J in Jgrid}
    chi = {J: ((curve[J][0] - tgt) / se) ** 2 for J in Jgrid}
    best = min(chi, key=chi.get)
    ok = [J for J in Jgrid if chi[J] <= chi[best] + Z ** 2]
    sens = pool_re([g["vetrovsky"], g["smarter_pa"], g["van_hoye_Coach_DG"]])
    chi_s = {J: ((curve[J][0] - sens["random"]) / sens["random_se"]) ** 2 for J in Jgrid}
    bs = min(chi_s, key=chi_s.get)
    return dict(target_smd=ref, J_sessions=best, ci=(min(ok), max(ok)), chi2_min=chi[best], curve_smd={J: c[0] for J, c in curve.items()},
                curve_sessions={J: c[1] for J, c in curve.items()}, boundary=best in (Jgrid[0], Jgrid[-1]),
                with_van_hoye=dict(target=sens, J=bs), dose="one '+1 session/week' item each week (the item form FitGraph Guidance gives the engine)",
                transfer="equal standardised response of steps / PA-goal adherence and resistance sessions (assumption, no source)")


def joint_all(obs, pgrid, Jgrid) -> dict:
    """Sensitivity: (psi, J) on all contrasts; direct in sessions, indirect on the SMD scale; Van Hoye pair with its covariance."""
    d, a, g = obs["direct_sessions"], obs["indirect_A_smd"], obs["indirect_G_smd"]
    S = np.array([[a["van_hoye_DG_MIG"][1] ** 2, obs["cov_van_hoye"]], [obs["cov_van_hoye"], g["van_hoye_Coach_DG"][1] ** 2]])
    Si = np.linalg.inv(S)
    best, tab = None, {}
    for p in pgrid:
        mA = m_A_smd(p)
        base = (((m_suzuki(p) - d["suzuki"][0]) / d["suzuki"][1]) ** 2 + ((m_gavanda(p) - d["gavanda"][0]) / d["gavanda"][1]) ** 2
                + ((mA - a["krukowski"][0]) / a["krukowski"][1]) ** 2)
        for J in Jgrid:
            mG = m_G_smd(p, J)[0]
            r = np.array([mA - a["van_hoye_DG_MIG"][0], mG - g["van_hoye_Coach_DG"][0]])
            c = base + float(r @ Si @ r) + ((mG - g["vetrovsky"][0]) / g["vetrovsky"][1]) ** 2 + ((mG - g["smarter_pa"][0]) / g["smarter_pa"][1]) ** 2
            tab[(p, J)] = c
            if best is None or c < tab[best]:
                best = (p, J)
    return dict(psi_A=best[0], J_sessions=best[1], chi2_min=tab[best], df=7 - 2, model_A_smd_at_best=m_A_smd(best[0]),
                model_G_smd_at_best=m_G_smd(*best)[0])


# ------------------------------------------------------------------ R5r-4 nutrition
def nutrition() -> dict:
    S = SMART_DIRECT
    goal = S["female"] * np.mean(S["goal_kcal"]["F"]) + (1 - S["female"]) * np.mean(S["goal_kcal"]["M"])
    red = 1 - goal / S["baseline_kcal_median"]
    J = {k: (-m / 100 / red, sd / math.sqrt(S["n"][k]) / 100 / red) for k, (m, sd) in S["energy_pct"].items()}
    diff = lambda a, b: ((J[b][0] - J[a][0]), math.sqrt(J[a][1] ** 2 + J[b][1] ** 2))
    cal = json.load(open(fe.R3_EST))["J_energy"]
    cal_pts = [(cal["per_period"]["months 0-6"], r3.CALERIE["cr"][0][1] / r3.CALERIE["target"]),
               (cal["per_period"]["months 6-24"], r3.CALERIE["cr"][1][1] / r3.CALERIE["target"])]
    pts = cal_pts + [J["FB"]]
    w = np.array([1 / s ** 2 for _, s in pts])
    est = float((w * np.array([m for m, _ in pts])).sum() / w.sum())
    se = float(1 / math.sqrt(w.sum()))
    chi = float(sum(((m - est) / s) ** 2 for m, s in pts))
    return dict(SMART_J=J, goal_kcal=goal, goal_reduction=red,
                tau_A_energy_J=dict(value=diff("PR", "PDA"), status="estimated; inactive in FitGraph (no kcal / C / F Analytics)",
                                    note="PDA shows intake against goals; PR records by hand: A on energy with goals"),
                tau_G_energy_J=dict(value=diff("PDA", "FB"), shared_arm="PDA shared with tau_A (covariance -Var(PDA))"),
                J_E=dict(value=est, se=se, ci=(est - Z * se, est + Z * se), chi2=chi, df=len(pts) - 1,
                         points=dict(CALERIE_0_6=cal_pts[0], CALERIE_6_24=cal_pts[1], SMART_FB_6mo=J["FB"]),
                         CALERIE_only=cal["J"], note="constant execution share of an energy target over matched periods; SMART self-report"),
                SMARTER_check=dict(calorie_goal_smd=e5.smd(e5.SMARTER["calorie_goal"][0], e5.SMARTER["calorie_goal"][1], *e5.SMARTER["n"]),
                                   meaning="feedback increment on top of goal display ~ 0 (digital messages)"),
                fat=dict(SMART_pct_kcal=S["fat_pct_kcal"], decision="SMART fat change follows an explicit fat goal; FitGraph emits no fat item: "
                                                                     "C:F own ratio kept under energy items (no transfer)"),
                protein="S07 Analytics without a standard, no study: structural 0; J_P 0.533 (range 0.295-0.533) kept",
                compensation_c=json.load(open(fe.R5_EST))["nutrition"]["compensation"])


def main():
    obs = observed()
    pgrid = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]
    Jgrid = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]
    ps = gls_psi(obs, pgrid)
    js = gls_J(obs, ps["psi_A"], Jgrid)
    jt = joint_all(obs, [round(x, 1) for x in np.arange(0.0, 1.0001, 0.1)], [round(x, 1) for x in np.arange(0.0, 1.0001, 0.1)])
    sd0 = pm(None, 12).std(ddof=1)
    out = dict(schema="fg_reset_001.r5r", prereg="docs/fg_reset_001_r5_prereg_rev.md", extraction=EXTRACTION,
               added_sources=dict(smart_direct=SMART_DIRECT, gavanda=GAVANDA, van_hoye_2015_digitised=VH15_DIGITISED, van_hoye_2018_table3=VH18_TABLE3),
               observed=obs, psi_A=ps, J_sessions=js, joint_all_sensitivity=jt,
               model_sd_sessions_condition0_12wk=float(sd0), suzuki_sd=r3.SUZUKI["sd"],
               J_sessions_R4=dict(value=0.5804, source="Gavanda APP - PDF", status="structural mismatch: Gavanda is execution of a prescribed plan, J moves planned days"),
               content=dict(analytics="structural 0", guidance="J_content = J_sessions (transfer, R4) reference; J_content = 0 = other end of the range (pilot)"),
               nutrition=nutrition(),
               sleep=dict(psi_A_sleep=0.0, source="NITE (first pass)"), caffeine="structural 0 (first pass)")
    out["psi_A"]["chi2"] = {str(k): v for k, v in out["psi_A"]["chi2"].items()}
    for k in ("curve_smd", "curve_sessions"):
        out["J_sessions"][k] = {str(a): b for a, b in out["J_sessions"][k].items()}
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("observed", "psi_A", "J_sessions", "joint_all_sensitivity", "model_sd_sessions_condition0_12wk")}, indent=1, default=str)[:7000])
    print(json.dumps(r["nutrition"]["J_E"], default=str), json.dumps(r["nutrition"]["tau_A_energy_J"], default=str), json.dumps(r["nutrition"]["tau_G_energy_J"], default=str))
