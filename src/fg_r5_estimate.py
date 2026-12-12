"""FG-RESET-001-R5 estimation (docs/fg_reset_001_r5_prereg.md). Output: calibration/fg_r5_estimates.json.

  R5-1  extracted contrasts (literature values with their location; nothing else enters the estimation)
  R5-2  exercise frequency tau_A: random-effects pool (Krukowski, Suzuki, Van Hoye DG - MIG) -> sessions/week;
        Analytics structures S1 ('discrepancy', R4) and S2 ('exec_gap') fitted by the R3/R4 Monte Carlo
  R5-3  exercise tau_G check: existing kernel (J_sessions) in a study-like condition vs Vetrovsky, SMARTER, Van Hoye CoachG - DG
  R5-4  nutrition: J_E comparison (CALERIE, SMART, SMARTER); compensation c of isocaloric protein items (PROMISS)
  R5-5  sleep Analytics psi_A_sleep from NITE (Fitbit TST), existing rule
Only literature values and the unrestricted demo population are used.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r3_estimate as r3  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

OUT = os.path.join(fe.ROOT, "calibration", "fg_r5_estimates.json")
Z = 1.959964
SD_SESS = r3.SUZUKI["sd"]          # SD of sessions/week used to transport standardised effects (Suzuki 2025; as R3)

# ------------------------------------------------------------------ R5-1 extracted values (location in each entry)
VAN_HOYE_2018 = dict(
    src="Van Hoye 2018 BMC Public Health 18:492, Table 2 (relative change scores %, mean +- SD, completers); n Methods",
    n=dict(MIG=50, PG=53, DG=48, CoachG=56),
    arms=dict(MIG="baseline PA report + one coach meeting; no feedback during 4 weeks", PG="Yamax pedometer (steps) + step diary",
              DG="SenseWear display: steps, MVPA, total EE in real time; individual goals put into the display; PA diary",
              CoachG="DG + 4 weekly 30-min face-to-face need-supportive coaching"),
    note="feedback devices returned after week 4; post = 1 week after the intervention; 3, 6, 12 months = follow-up without devices",
    MVPA={"MIG": [(9.6, 34.0), (18.0, 50.4), (9.3, 45.5), (10.5, 42.0)], "PG": [(21.1, 65.1), (28.2, 70.6), (24.2, 58.9), (17.4, 54.0)],
          "DG": [(8.4, 39.5), (-1.7, 37.1), (11.8, 46.0), (-6.7, 33.9)], "CoachG": [(22.9, 39.0), (35.2, 56.0), (29.4, 63.3), (18.3, 56.0)]},
    steps={"MIG": [(6.7, 26.0), (7.8, 24.4), (2.8, 23.0), (3.9, 22.6)], "PG": [(13.1, 30.9), (17.6, 33.4), (12.7, 20.3), (7.0, 21.5)],
           "DG": [(4.4, 25.9), (2.3, 21.4), (2.5, 22.9), (-0.2, 23.2)], "CoachG": [(20.7, 29.9), (18.9, 31.9), (17.3, 27.3), (13.6, 28.2)]},
    PAL={"MIG": [(0.6, 7.0), (3.0, 8.4), (0.6, 7.4), (1.5, 8.4)], "PG": [(0.7, 8.1), (1.8, 9.9), (2.4, 7.9), (1.1, 7.0)],
         "DG": [(0.1, 8.6), (-1.0, 7.5), (0.9, 8.7), (-1.5, 7.9)], "CoachG": [(4.2, 7.7), (6.0, 8.1), (4.9, 9.4), (2.5, 8.2)]},
    times=("post", "3m", "6m", "12m"))
VAN_HOYE_2015 = dict(src="Van Hoye 2015 IJERPH 12:6561, Table 1 baseline steps/day mean (SD); Results 3.3-3.4",
                     steps_baseline=dict(MIG=(9855, 2983, 54), PG=(8840, 2306, 55), DG=(11079, 3431, 56), CoachG=(9978, 2940, 56)),
                     coach_minus_display_post_steps=(1503, 324), display_week4_within_steps=(-893, 340))
KRUKOWSKI = dict(r3.KRUKOWSKI, comparator="arms differ only in feedback provision (Table 1); PA pool: 10 comparisons from 6 studies "
                 "(Lukkahatai, Prestwich 2017, Lawrie, Prestwich 2016, Fanning, Paschali); feedback = display / graphical summary of own data "
                 "(Table 3); Fanning arms also with goal setting", role="tau_A")
SUZUKI = dict(r3.SUZUKI, comparator="FB: daily e-mailed sheet visualising own record (playtime, times/week, interruptions), Section 2.3; "
              "NF: programme only; 12 weeks; workers, Japan", role="tau_A")
VETROVSKY = dict(src="Vetrovsky 2022 BJSM 56:1366, Results and Table 2", md=926.0, ci=(651.0, 1201.0), i2=0.87, k=78,
                 md_goal_control=(710.0, 459.0, 961.0), follow_up=(413.0, 210.0, 615.0),
                 model1=dict(intercept=334.0, duration_wk=-11.2, set_goal=548.0, counselling=1025.0, diary=521.0, print=235.0,
                             website=-149.0, mobile_app=-150.0, text=498.0, incentives=524.0), median_weeks=12, role="tau_G")
SMARTER = dict(src="Burke 2022 JMIR 24:e38243 (weight); Burke 2025 Obesity 33:478 Table 1 (12-month means, SD)", n=(251, 251),
               calorie_goal=((45.8, 21.9), (45.8, 19.5)), pa_goal=((102.5, 80.5), (109.5, 83.4)), fat_goal=((21.0, 12.4), (21.9, 13.5)),
               weight_pct_diff=(-0.27, -1.57, 1.03), weight_kg=(-2.34, -1.98), comparator="both: Fitbit app with own intake / PA summaries "
               "and goals; SM+FB adds up to 3 tailored messages/day with suggestions", role="tau_G")
SMART = dict(src="Ambeba 2015 J Cardiovasc Nurs 30:35 (24-h recalls; SMART, 24 months)", n=(140, 70), energy_pct=(-14.0, -22.8), p_energy=0.02,
             fat_pct=(-4.7, -10.4), p_fat=0.09, baseline_kcal=2090.0, female=0.848, goal_kcal=dict(F=(1200.0, 1500.0), M=(1500.0, 1800.0)),
             note="no-DFB arm = paper diary + PDA pooled by the authors; all arms: 39 group sessions and energy / fat goals; self-report", role="tau_G")
PROMISS = r3.PROMISS
NITE = dict(src="Spina 2023 Sleep 46:zsad167, Table 3 (baseline-adjusted, multiple imputation) and Table 1", n=(57, 56), weeks=5,
            fitbit_tst_diff_min=(-3.14, -24.60, 18.32), diary_tst_diff_min=(-2.85, -21.18, 15.49), fitbit_tst_baseline_h=(6 + 53 / 60, 57 / 60),
            comparator="I: Fitbit + EEG headband sleep data with interpretation guidance; C: sleep education and hygiene; both 1 session + 2 calls",
            role="tau_A (sleep duration)")
CHIKAMA = dict(src="Chikama 2026 Geriatr Gerontol Int e70756, Table 3", AIS_change_3m=dict(A=(-1.8, 0.41), B=(-2.4, 0.41), C_report_only=(-0.13, 0.41)),
               note="AIS only; no sleep duration; no no-report arm: not used for psi_A_sleep")


def smd(a, b, na, nb):
    """(d, se) of arm b minus arm a from (mean, sd) pairs."""
    sp = math.sqrt(((na - 1) * a[1] ** 2 + (nb - 1) * b[1] ** 2) / (na + nb - 2))
    d = (b[0] - a[0]) / sp
    return d, math.sqrt(1 / na + 1 / nb + d * d / (2 * (na + nb)))


def pool(est):
    """Fixed effect and DerSimonian-Laird random effects of [(mu, se), ...]."""
    mu, se = np.array([e[0] for e in est]), np.array([e[1] for e in est])
    w = 1 / se ** 2
    fe_ = float((w * mu).sum() / w.sum())
    Q = float((w * (mu - fe_) ** 2).sum())
    tau2 = max(0.0, (Q - (len(mu) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (se ** 2 + tau2)
    re = float((wr * mu).sum() / wr.sum())
    return dict(fixed=fe_, fixed_se=float(1 / math.sqrt(w.sum())), random=re, random_se=float(1 / math.sqrt(wr.sum())), Q=Q, tau2=tau2, k=len(mu))


# ------------------------------------------------------------------ R5-2 tau_A frequency
def van_hoye_contrasts() -> dict:
    v, n = VAN_HOYE_2018, VAN_HOYE_2018["n"]
    out = {}
    for var in ("MVPA", "steps", "PAL"):
        out[var] = {}
        for k, t in enumerate(v["times"]):
            out[var][t] = {f"{b}-{a}": smd(v[var][a][k], v[var][b][k], n[a], n[b])
                           for a, b in (("MIG", "DG"), ("DG", "CoachG"), ("MIG", "PG"), ("PG", "DG"), ("MIG", "CoachG"))}
    return out


def tau_A_target() -> dict:
    vh = van_hoye_contrasts()
    k = (r3.KRUKOWSKI["d"] * SD_SESS, (r3.KRUKOWSKI["ci"][1] - r3.KRUKOWSKI["ci"][0]) / (2 * Z) * SD_SESS)
    s = (r3.SUZUKI["fb"] - r3.SUZUKI["nf"], math.sqrt(r3.SUZUKI["sd"] ** 2 / r3.SUZUKI["n"][0] + r3.SUZUKI["sd"] ** 2 / r3.SUZUKI["n"][1]))
    res = {}
    for var in ("MVPA", "steps"):
        d, se = vh[var]["post"]["DG-MIG"]
        res[var] = pool([k, s, (d * SD_SESS, se * SD_SESS)])
    return dict(krukowski=k, suzuki=s, van_hoye_DG_minus_MIG={var: vh[var]["post"]["DG-MIG"] for var in ("MVPA", "steps", "PAL")},
                pooled_reference=res["MVPA"], pooled_steps_sensitivity=res["steps"], R3_R4_target=r3.dN_obs(), van_hoye=vh,
                unit="sessions/week (standardised difference x SD 2.0)")


def sessions_mc(psi, rule, n=300, weeks=26, guidance=None):
    """Mean executed sessions/week over weeks 1..weeks-1 (R3/R4 MC with p_exec_week). psi None = condition 0 (no Analytics).
    guidance: None or BehaviourR -> every week one '+1 session/week' item decided by its kernel (study-like tau_G condition)."""
    people, bp = r3.mc_traits(n, {})
    tot, cnt = 0.0, 0
    for tr, crn in people:
        hist = []
        for week in range(weeks):
            pb = bv.base_plan(tr, week, crn, bp)
            plan = pb
            if psi is not None and week > 0:
                nw = max(1, min(4, week))
                s4 = sum(1 for d in hist if d >= week * 7 - 28) / nw
                plan = bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=s4, sleep_mean_h=None), tr, week, crn,
                                    bv.BehaviourParamsV2(psi_A=psi, pi_A_rule=rule))
            if guidance is not None and week > 0:
                it = dict(item_id=f"w{week}-sessions-0", domain="sessions", target_var="sessions_per_week", direction="increase",
                          magnitude=1, unit="session", valid_days=7, constraints={})
                dec = fe.decide(it, week, crn, guidance)
                if dec["J"] > 0:
                    plan = bv.apply_guidance(plan, [it], [dec], tr, crn, week, 70.0)
            pe = bv.p_exec_week(tr, plan)
            ex = [week * 7 + d for d in plan.train_days if crn.u("exec", week * 7 + d) < pe]
            hist.extend(ex)
            if week > 0:
                tot += len(ex)
                cnt += 1
    return tot / cnt


def fit_rule(rule, target, n=300):
    base = sessions_mc(None, rule, n)
    f = lambda p: sessions_mc(p, rule, n) - base
    grid = {p: f(p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)}
    at1 = grid[1.0]
    if at1 < target:
        return dict(rule=rule, psi=None, reproducible=False, dN_at_psi1=at1, grid=grid, base_sessions=base)
    return dict(rule=rule, psi=brentq(lambda p: f(p) - target, 0.0, 1.0, xtol=1e-4), reproducible=True, dN_at_psi1=at1, grid=grid,
                base_sessions=base)


def psi_block(n=300) -> dict:
    T = tau_A_target()
    ref = T["pooled_reference"]
    tgt, se = ref["random"], ref["random_se"]
    fits = {r: fit_rule(r, tgt, n) for r in ("discrepancy", "exec_gap")}
    ok = [r for r in ("exec_gap", "discrepancy") if fits[r]["reproducible"]]
    chosen = ok[0] if ok else max(fits, key=lambda r: fits[r]["dN_at_psi1"])
    psi = fits[chosen]["psi"] if fits[chosen]["reproducible"] else 1.0
    lo_t, hi_t = max(0.0, tgt - Z * se), tgt + Z * se
    b = {}
    for name, t in (("lo", lo_t), ("hi", hi_t)):
        r = fit_rule(chosen, t, n) if t > 0 else dict(psi=0.0, reproducible=True)
        b[name] = r["psi"] if r["reproducible"] else 1.0
    fx = fit_rule(chosen, ref["fixed"], n)
    return dict(target=T, objective="argmin_psi in [0,1] (dN(psi) - tau_A)^2, dN = executed sessions/week A - 0 (300 persons x 26 weeks)",
                fits=fits, selected_rule=chosen, psi_A=psi, reproducible=bool(fits[chosen]["reproducible"]),
                bounds=dict(target_ci=(lo_t, hi_t), psi=b), fixed_effect_target=dict(target=ref["fixed"], psi=fx["psi"] if fx["reproducible"] else 1.0),
                selection_rule="prereg R5-2: the structure that reproduces the target; S2 ('exec_gap') if both; else larger maximum (boundary)")


# ------------------------------------------------------------------ R5-3 tau_G check (exercise)
def steps_sd() -> float:
    v = VAN_HOYE_2015["steps_baseline"].values()
    return math.sqrt(sum((n - 1) * s * s for _, s, n in v) / sum(n - 1 for _, _, n in v))


def tau_G_check(psi, rule, n=300) -> dict:
    sd = steps_sd()
    m1 = VETROVSKY["model1"]
    digital = m1["intercept"] + m1["set_goal"] + m1["mobile_app"] + m1["duration_wk"] * VETROVSKY["median_weeks"]
    ev = dict(vetrovsky_pooled=(VETROVSKY["md"] / sd * SD_SESS, (VETROVSKY["ci"][1] - VETROVSKY["ci"][0]) / (2 * Z) / sd * SD_SESS),
              vetrovsky_goal_app_no_counselling_12wk=(digital / sd * SD_SESS, None),
              smarter_pa_goal=tuple(x * SD_SESS for x in smd(SMARTER["pa_goal"][0], SMARTER["pa_goal"][1], *SMARTER["n"])),
              van_hoye_coach_minus_display_mvpa=tuple(x * SD_SESS for x in van_hoye_contrasts()["MVPA"]["post"]["CoachG-DG"]))
    sym, beh = fe.r4_reference()
    A = sessions_mc(psi, rule, n)
    B = sessions_mc(psi, rule, n, guidance=beh)
    A0, B0 = sessions_mc(None, rule, n), sessions_mc(None, rule, n, guidance=beh)
    return dict(evidence_sessions_per_week=ev, steps_sd=sd, model=dict(A=A, B=B, tau_G=B - A, J_sessions=beh.J_eff_domain["sessions"],
                without_analytics=dict(A=A0, B=B0, tau_G=B0 - A0, note="same item without pi_A: separates the coasting branch (a Guidance "
                                       "day above the own plan is removed by pi_A w.p. psi_A)"),
                dose="one '+1 session/week' item every week (the studies' doses are not reported in sessions: assumption)"))


# ------------------------------------------------------------------ R5-4 nutrition
def nutrition_block() -> dict:
    S = SMART
    goal = S["female"] * np.mean(S["goal_kcal"]["F"]) + (1 - S["female"]) * np.mean(S["goal_kcal"]["M"])
    red = 1 - goal / S["baseline_kcal"]
    se_diff = abs(S["energy_pct"][1] - S["energy_pct"][0]) / norm.ppf(1 - S["p_energy"] / 2)
    sm = SMARTER
    dP_kcal = 4 * PROMISS["dP_g"]
    c = 1 - PROMISS["dE_kcal"] / dP_kcal
    c_lo, c_hi = 1 - PROMISS["dE_ci"][1] / dP_kcal, 1 - PROMISS["dE_ci"][0] / dP_kcal
    calerie = json.load(open(fe.R3_EST))["J_energy"]
    return dict(J_E=dict(CALERIE=calerie.get("J", calerie.get("J_E")), CALERIE_record=calerie,
                         SMART=dict(goal_kcal=goal, goal_reduction=red, J_noFB=-S["energy_pct"][0] / 100 / red, J_FB=-S["energy_pct"][1] / 100 / red,
                                    increment=(-(S["energy_pct"][1] - S["energy_pct"][0]) / 100 / red, se_diff / 100 / red), measure="24-h recall (self-report)"),
                         SMARTER=dict(calorie_goal_smd=smd(sm["calorie_goal"][0], sm["calorie_goal"][1], *sm["n"]),
                                      fat_goal_smd=smd(sm["fat_goal"][0], sm["fat_goal"][1], *sm["n"]), weight_pct=sm["weight_pct_diff"]),
                         decision="kept 0.511 (CALERIE, DLW): SMART is self-reported with group sessions in both arms; SMARTER (digital, the "
                                  "FitGraph-like contrast) shows no feedback increment; no objective estimate differs from CALERIE"),
                compensation=dict(c=float(min(1.0, max(0.0, c))), c_raw=c, ci=(max(0.0, c_lo), min(1.0, c_hi)), ci_raw=(c_lo, c_hi),
                                  dP_kcal=dP_kcal, dE_kcal=PROMISS["dE_kcal"], formula="c = 1 - dE / (4 dP); clipped to [0, 1]",
                                  meaning="share of the added protein energy offset by lower C + F when the advice says energy stays the same"),
                analytics="structural: S07 shows protein without a recommended intake; no kcal / C / F Analytics; pi_A nutrition = pi_0")


# ------------------------------------------------------------------ R5-5 sleep
def sleep_block() -> dict:
    mu, sd = NITE["fitbit_tst_baseline_h"]
    p_trig = float(norm.cdf((6.5 - mu) / sd))
    d, lo, hi = NITE["fitbit_tst_diff_min"]
    per = 15.0 * p_trig
    return dict(rule="existing: 7-day mean < 6.5 h -> bedtime 15 min earlier w.p. psi_A_sleep", p_trigger=p_trig, expected_min_at_psi1=per,
                psi_unconstrained=d / per, psi_A_sleep=float(min(1.0, max(0.0, d / per))), psi_hi=float(min(1.0, max(0.0, hi / per))),
                psi_hi_raw=hi / per, status="calibrated, boundary 0 (point estimate negative); upper 95 % end not constrained below 1",
                NITE=NITE, chikama=CHIKAMA, J_sleep="kept (JITAI 0.933; Tasali range)")


def main():
    out = dict(schema="fg_reset_001.r5", prereg="docs/fg_reset_001_r5_prereg.md",
               sources=dict(van_hoye_2018=VAN_HOYE_2018, van_hoye_2015=VAN_HOYE_2015, krukowski=KRUKOWSKI, suzuki=SUZUKI, vetrovsky=VETROVSKY,
                            smarter=SMARTER, smart=SMART, promiss=PROMISS, nite=NITE, chikama=CHIKAMA))
    out["psi_A"] = psi_block()
    out["tau_G_exercise"] = tau_G_check(out["psi_A"]["psi_A"], out["psi_A"]["selected_rule"])
    out["nutrition"] = nutrition_block()
    out["sleep"] = sleep_block()
    out["caffeine"] = dict(analytics="structural: S06 is an observational caffeine-performance comparison with no standard; no study of "
                                     "caffeine Analytics or feedback alone found (search 2026-12-09); pi_A caffeine = pi_0", J_caffeine="R4 kept")
    out["content"] = dict(analytics="structural: S01 / S03 / S04 descriptive, no standard; joint change through frequency and the existing "
                                    "RIR load progression only", guidance="J = J_sessions (R4 transfer) kept")
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("psi_A", "tau_G_exercise", "nutrition", "sleep")}, indent=1, default=str)[:9000])
