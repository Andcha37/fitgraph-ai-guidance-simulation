"""FG-P3-005 / FG-P4-003: literature-based parameters and functions that replace arbitrary constants.

Every entry carries its source, population, unit conversion and an evidence_type:
    constraint | source_reported | locally_fitted | transferred | scenario | engineering | excluded
`transferred` = taken from a source whose population or unit differs from the target (the difference is stated).
Nothing here is fitted to KNHANES; all values come from published papers or the GymStreak CC BY aggregate CSVs.
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- energy: PAL (Kim EK et al. 2017, Nutr Res Pract 11:300)
# Results / Table 2: 71 healthy Korean adults 20-49 y (35 M / 36 F); TEE by DLW (14 d), REE by indirect calorimetry
# (ventilated hood); PAL = TEE_DLW / REE_measured. M 1.55 +- 0.19, F 1.46 +- 0.16.
PAL_DLW = {"M": (1.55, 0.19), "F": (1.46, 0.16)}
PAL_SOURCE = dict(source="Kim EK et al. 2017 Nutr Res Pract 11(4):300-306, Results/Table 2", evidence_type="transferred",
                  note="20-49 y healthy Korean adults (not a resistance-training sample); PAL uses measured REE, the "
                       "simulator uses Mifflin RMR as the REE proxy; 50-64 y are an extrapolation (Han 2023 PACT-DLW, "
                       "141 adults 50.5 +- 18.8 y, gives no PAL table in the accessible text: ACCESS_BLOCKED)")
PAL_TRUNC_SD = 3.0                  # engineering: +-3 SD bound for the normal draw (keeps PAL_total > 1)


def pal_total(sex: str, z: float) -> float:
    """Legacy (FG-P3-005): Kim 2017 by sex, z clipped at +-3 SD (a point mass at the bounds, not a truncation)."""
    m, s = PAL_DLW[sex]
    return m + s * max(-PAL_TRUNC_SD, min(PAL_TRUNC_SD, z))


# FG-P3-006 (14.2/14.3): Han et al. 2023 J Nutr Health 56(4):391 (doi 10.4163/jnh.2023.56.4.391), Table 2 p.397,
# 141 Korean adults, PAL = TEE_DLW / REE (measured): 20-39 y M 1.54 +- 0.20, F 1.52 +- 0.19; 40-64 y M 1.56 +- 0.14,
# F 1.44 +- 0.15. 18-19 y use 20-39 y (transfer). Kim 2017 kept for comparison ('kim2017').
PAL_HAN2023 = {("M", "20-39"): (1.54, 0.20), ("F", "20-39"): (1.52, 0.19), ("M", "40-64"): (1.56, 0.14), ("F", "40-64"): (1.44, 0.15)}
PAL_HAN_SOURCE = dict(source="Han et al. 2023 J Nutr Health 56(4):391, Table 2 (PAL_DLW by age group and sex)", evidence_type="transferred",
                      note="REE measured (simulator uses Mifflin RMR); not a resistance-training sample; 18-19 y from 20-39 y; "
                           "sample overlap with Kim 2017 not reported")


def truncated_normal_z(z: float, bound: float = PAL_TRUNC_SD) -> float:
    """Map a standard-normal draw to N(0,1) truncated at +-bound by the inverse CDF (keeps the CRN draw, no point mass)."""
    from scipy.special import ndtr, ndtri
    lo, hi = ndtr(-bound), ndtr(bound)
    return float(ndtri(lo + ndtr(z) * (hi - lo)))


def pal_total_v2(sex: str, age: float, z: float, source: str = "han2023", trunc: str = "truncnorm") -> float:
    if source == "kim2017":
        m, s = PAL_DLW[sex]
    elif source == "han2023":
        m, s = PAL_HAN2023[(sex, "20-39" if age < 40 else "40-64")]
    else:
        raise ValueError(source)
    zz = truncated_normal_z(z) if trunc == "truncnorm" else max(-PAL_TRUNC_SD, min(PAL_TRUNC_SD, z))
    return m + s * zz


# ---------------------------------------------------------------- energy: session MET (2024 Adult Compendium, 19-59 y)
# Conditioning exercise page: 02054 3.5 "multiple exercises, 8-15 reps at varied resistance"; 02052 5.0 "squats,
# deadlift, slow or explosive effort"; 02050 6.0 "power lifting or body building, vigorous effort". Values are gross
# METs (1 MET = 3.5 ml/kg/min ~ 1 kcal/kg/h). Older Adult Compendium (MET60) not accessed: ACCESS_BLOCKED; 60-64 y use
# the adult values (transferred).
MET_CODES = {"02054": 3.5, "02052": 5.0, "02050": 6.0}
MET_REPLACED = 1.0                  # scenario: MET of the activity the session replaces (directive example; 1.5 sensitivity)
MET_SOURCE = dict(source="2024 Adult Compendium of Physical Activities, conditioning exercise codes 02050/02052/02054",
                  evidence_type="source_reported", note="rule mapping a session to a code is engineering; replaced-activity MET is a scenario")


def session_met(direct_squat_dl_sets: int, total_sets: int, vigorous: bool = False) -> tuple[float, str]:
    """Compendium code for a session: 02052 if squat/deadlift sets are at least half of the session, else 02054.
    `vigorous` (02050) is a sensitivity option only."""
    if vigorous:
        return MET_CODES["02050"], "02050"
    if total_sets > 0 and direct_squat_dl_sets / total_sets >= 0.5:
        return MET_CODES["02052"], "02052"
    return MET_CODES["02054"], "02054"


def session_energy_kj(gross_met: float, bw_kg: float, minutes: float, met_replaced: float = MET_REPLACED) -> float:
    """E_ex = 4.184 (MET_session - MET_replaced) W minutes / 60 (kcal -> kJ)."""
    return 4.184 * max(0.0, gross_met - met_replaced) * bw_kg * minutes / 60.0


# FG-P3-006 (14.2): Older Adult Compendium 2024 (MET60 = multiples of 2.7 ml O2/kg/min): 0205460 = 4.3 (multiple exercises,
# 8-15 reps), 0205160 = 3.0 (light squats), 0205360 = 2.3 (light RT). 02052 (squat/deadlift effort) has no matching older
# code -> the adult absolute O2 (5.0 x 3.5 ml/kg/min) is transferred. Replaced activity on the same absolute O2 basis as
# adults (1.0 MET = 3.5 ml/kg/min). Energy with 5 kcal per litre O2 (directive formula).
MET60 = {"0205460": 4.3, "0205160": 3.0, "0205360": 2.3}
OLDER_MAP = {"02054": ("0205460", None), "02052": (None, "adult_absolute_transfer"), "02050": (None, "adult_absolute_transfer")}
OLDER_AGE = 60.0
MET60_SOURCE = dict(source="2024 Older Adult Compendium of Physical Activities (conditioning codes 0205160/0205360/0205460)",
                    evidence_type="transferred", note="MET60 based on 2.7 ml/kg/min; 02052/02050 without older equivalent use adult absolute O2")


def session_energy_kj_age(code: str, gross_met: float, bw_kg: float, minutes: float, age: float,
                          met_replaced: float = MET_REPLACED, older: bool = True) -> float:
    """Adult (< 60 y or older=False): legacy kcal/kg/h formula. 60+ y: O2-based with MET60 where a matching code exists."""
    if not older or age < OLDER_AGE:
        return session_energy_kj(gross_met, bw_kg, minutes, met_replaced)
    c60, _ = OLDER_MAP.get(code, (None, None))
    vo2_sess = MET60[c60] * 2.7 if c60 else gross_met * 3.5          # ml O2/kg/min
    vo2_repl = met_replaced * 3.5
    return 4.184 * max(0.0, vo2_sess - vo2_repl) * 5.0 / 1000.0 * bw_kg * minutes


# ---------------------------------------------------------------- session time (GymStreak 2026, CC BY 4.0)
# q4_session_length.csv, app-timed sessions (10 min-4 h): median 51.117 min and median 19 sets -> 2.690 min per set
# including rest. Rest in the app is not recorded separately; the simulator's default rest 120 s is engineering.
GS_MIN_PER_SET = 51.117 / 19.0
DEFAULT_REST_S = 120


def set_minutes(rest_s: float) -> float:
    """Minutes per working set: GymStreak median including rest, shifted by the planned rest difference."""
    return max(0.5, GS_MIN_PER_SET + (rest_s - DEFAULT_REST_S) / 60.0)


# ---------------------------------------------------------------- sets / reps (GymStreak 2026, CC BY 4.0)
# q4_sets_per_exercise.csv: p25 3, median 3, p75 4; share exactly 3 = 0.519, exactly 4 = 0.367. The remaining 0.114 is
# split equally over 2 and 5 (the split is not reported: engineering).
SETS_PMF = {2: 0.057, 3: 0.519, 4: 0.367, 5: 0.057}
# b2_rep_ranges_by_sex.csv: (p25, median, p75) reps per set by sex and lift; accessories use 'all weighted exercises'.
REPS_Q = {("male", "bench"): (7, 10, 11), ("male", "squat"): (7, 10, 10), ("male", "deadlift"): (6, 10, 11),
          ("female", "bench"): (8, 10, 12), ("female", "squat"): (8, 10, 12), ("female", "deadlift"): (8, 10, 12),
          ("male", "other"): (10, 10, 12), ("female", "other"): (10, 11, 13)}
GYMSTREAK_SOURCE = dict(source="GymStreak (2026) How lifters actually train, CSVs q4_sets_per_exercise, b2_rep_ranges_by_sex, "
                               "q4_session_length (n = 149,299 app users, Dec 2019-Sep 2026)", evidence_type="transferred",
                        note="international app users, not Korean adults; pooled over users and sets")


def draw_sets(u: float) -> int:
    acc = 0.0
    for k, p in SETS_PMF.items():
        acc += p
        if u < acc:
            return k
    return max(SETS_PMF)


def draw_reps(sex: str, lift: str | None, u: float) -> int:
    """Piecewise-linear quantile function through (0.25, p25), (0.5, p50), (0.75, p75), held flat outside."""
    q = REPS_Q[("male" if sex == "M" else "female", lift if lift in ("bench", "squat", "deadlift") else "other")]
    if u <= 0.25:
        v = q[0]
    elif u <= 0.5:
        v = q[0] + (q[1] - q[0]) * (u - 0.25) / 0.25
    elif u <= 0.75:
        v = q[1] + (q[2] - q[1]) * (u - 0.5) / 0.25
    else:
        v = q[2]
    return int(round(v))


# ---------------------------------------------------------------- execution (Cox et al. 2025 IJBNPA 23:7, Table 2)
# Studies whose adherence = sessions completed / sessions prescribed (Results; refs 30, 31, 35-38, 49, 50, 54):
# Dieter 92.5, Donkers 74.9, Lee 2022 89, Moutzouri 70, Muntaner-Mas 95, Gohir 87.9 +- 14.3, Granet 81, Tanhan 92
# (Nabutovsky "100 +- 110" is not a proportion and is excluded). Mean = 85.29 %.
# Between-person SD: only Gohir 2021 reports one (14.3 % at mean 87.9 %): Beta concentration
# kappa = m(1-m)/s^2 - 1 = 4.20 (no binomial correction: the number of prescribed sessions is not given, so 4.20 is the
# lower bound of kappa, i.e. the widest between-person spread).
ADHERENCE_STUDIES = {"Dieter 2024": 92.5, "Donkers 2020": 74.9, "Lee 2022": 89.0, "Moutzouri 2024": 70.0,
                     "Muntaner-Mas 2021": 95.0, "Gohir 2021": 87.9, "Granet 2023": 81.0, "Tanhan 2024": 92.0}
P_EXEC_MEAN = float(np.mean(list(ADHERENCE_STUDIES.values()))) / 100.0
P_EXEC_KAPPA = 0.879 * 0.121 / 0.143 ** 2 - 1.0
EXEC_SOURCE = dict(source="Cox ER et al. 2025, Int J Behav Nutr Phys Act 23:7, Results and Table 2 (session-completion studies)",
                   evidence_type="transferred",
                   note="RCT participants, many clinical groups, mHealth-prescribed RT; not habitual Korean lifters. "
                        "Mean of 8 study means (unweighted); kappa from one study")


# ---------------------------------------------------------------- sleep variability (Messman et al. 2022 J Sleep Res)
# Eight pooled datasets of healthy sleepers (N = 2,404; 26,121 nights). Actigraphy sleep duration: iSD 77.41 min,
# RMSSD 108.89 min. Under a stationary AR(1): rho = 1 - RMSSD^2/(2 iSD^2), sigma_eps = iSD sqrt(1 - rho^2).
# CARDIA 2007 (actigraphy) reports a within-person daily SD of 1.26 h: consistent (77.4 min = 1.29 h).
SLEEP_ISD_MIN = 77.41
SLEEP_RMSSD_MIN = 108.89
SLEEP_RHO = 1.0 - SLEEP_RMSSD_MIN ** 2 / (2.0 * SLEEP_ISD_MIN ** 2)
SLEEP_SD_H = SLEEP_ISD_MIN / 60.0                      # stationary SD of the AR(1) deviation (h)
SLEEP_TRUNC_SD = 3.0                                    # engineering: deviation bounded at +-3 iSD (physical range)
SLEEP_SOURCE = dict(source="Messman BA et al. 2022 J Sleep Res (actigraphy iSD 77.41, RMSSD 108.89 min); CARDIA 2007 within-person SD 1.26 h",
                    evidence_type="transferred",
                    note="pooled-group iSD and RMSSD; a person-level rho differs from one computed from group means; "
                         "weekday/weekend pattern is part of the iSD, not modelled separately")


# ---------------------------------------------------------------- caffeine -> sleep (Gardiner et al. 2025 Sleep 48:zsae230)
# 23 males 25.3 +- 5.0 y, habitual intake 112 +- 81 mg/d; PSG TST difference vs placebo (linear mixed model):
# 400 mg at 4 / 8 / 12 h before bed: -50.6 (p<.001) / -28.7 (p=.076) / -30.0 (p=.060) min.
# 100 mg: "no significant effects" (p > .05); point estimates are in Supplementary Table 4, which could not be opened
# (ACCESS_BLOCKED). Dose is interpolated linearly through (0 mg, 0) and (400 mg, f400) -- a transfer assumption;
# scenario 'threshold100' sets doses <= 100 mg to 0.
GARDINER_H = np.array([4.0, 8.0, 12.0])
GARDINER_400 = np.array([-50.6, -28.7, -30.0])           # minutes
CAF_SOURCE = dict(source="Gardiner C et al. 2025 Sleep 48(4):zsae230 (PMC11985402), Results: objective sleep",
                  evidence_type="transferred",
                  note="young men, single doses, PSG; h < 4 held at the 4 h value, 12-24 h linearly to 0 at 24 h "
                       "(unidentified tail, scenario), multiple events summed (additivity unidentified)")


def f_caffeine_min(mg: float, hours_before_bed: float, mode: str = "linear") -> float:
    """Signed TST change (minutes) caused by one caffeine event of `mg` taken `hours_before_bed` before bedtime."""
    if mg <= 0:
        return 0.0
    if mode == "threshold100" and mg <= 100:
        return 0.0
    h = hours_before_bed
    if h <= GARDINER_H[0]:
        v = GARDINER_400[0]
    elif h <= GARDINER_H[-1]:
        v = float(np.interp(h, GARDINER_H, GARDINER_400))
    elif h < 24.0:
        v = GARDINER_400[-1] * (24.0 - h) / 12.0
    else:
        v = 0.0
    if mode == "piecewise":
        # FG-P3-006: dose curve through (0, 0), (100 mg, r100 f400), (400 mg, f400); r100 = 4.4/50.6 from the 4 h dose
        # contrast (400 vs placebo -50.6, 400 vs 100 -46.2 min), transferred to 8/12 h; above 400 mg linear (extrapolation)
        r = GARDINER_R100 * mg / 100.0 if mg <= 100 else GARDINER_R100 + (1.0 - GARDINER_R100) * (mg - 100.0) / 300.0
        return v * r
    return v * mg / 400.0


GARDINER_R100 = (50.6 - 46.2) / 50.6


# ---------------------------------------------------------------- BIA measurement error (Looney et al. 2024 Front Nutr 11:1491931)
# InBody 770, 14 adults (11 M), 5 visits x duplicates. Tables 2/3, kg: body mass day 0.7 / test 0.0; FM 0.5 / 0.2;
# SMM 0.3 / 0.1. Combined as independent components: sqrt(day^2 + test^2). Bias vs DXA (FM -2.9 +- 2.0 kg,
# FFM +2.8 +- 2.1 kg) is a method difference and is NOT added (the simulator's SMM/FM are on the BIA scale).
BIA_SD = {"W": math.hypot(0.7, 0.0), "FM": math.hypot(0.5, 0.2), "SMM": math.hypot(0.3, 0.1)}
BIA_SD_TEST_ONLY = {"W": 0.0, "FM": 0.2, "SMM": 0.1}      # sensitivity: day component already in latent W/ECF/G
BIA_SOURCE = dict(source="Looney DP et al. 2024 Front Nutr 11:1491931, Tables 2-3", evidence_type="transferred",
                  note="young military-age adults, one device; the day component may contain real water change that "
                       "the latent model already produces (double counting checked with the test-only sensitivity)")


# ---------------------------------------------------------------- strength decay after cessation (Ogasawara et al. 2013 EJAP)
# Periodic group, bench press 1RM: -2.0 % during the first and -3.3 % during the second 3-week detraining (Results),
# untrained young Japanese men after 6 weeks of training. Ogasawara 2011: no significant 1RM loss after 3 weeks.
# d_j = lambda S_j a_j(t), a_j = 1 only after 7 consecutive days without exposure to lift j (a single rest day never
# costs strength) and only while S_j > S0_j (trained surplus; the person's habitual level is not eroded).
# Fit: the loss accrues over days 8..21 of a 21-day gap (14 days): lambda = -ln(0.980 x 0.967) / (2 x 14).
DECAY_GAP_DAYS = 7
DECAY_LAMBDA = -math.log(0.980 * 0.967) / (2 * (21 - DECAY_GAP_DAYS))     # legacy (FG-P3-005): assumed days 8-21 of each block
# FG-P3-006: refit with the engine's own gap rule. One 6-week cessation: the 7-day rule switches decay on from day 8 and it
# stays on for the second block, so the loss accrues on 14 + 21 = 35 days: lambda = -ln(0.980 x 0.967)/35
# (predicts -2.1 % after 3 weeks and -3.2 % in the next 3 weeks; observed -2.0 / -3.3 %).
DECAY_LAMBDA_V2 = -math.log(0.980 * 0.967) / 35.0
DECAY_SOURCE = dict(source="Ogasawara R et al. 2013 Eur J Appl Physiol (doi 10.1007/s00421-012-2511-9), Results (1RM -2.0 %, -3.3 %)",
                    evidence_type="locally_fitted",
                    note="small sample, bench only, novices; Bosquet 2013 meta-analysis not accessed (ACCESS_BLOCKED); "
                         "7-day gap rule and S0 floor are structural choices; d = 0 kept as a scenario")


# ---------------------------------------------------------------- nutrition variance ratio (Seoul 2013 Br J Nutr 110:2098)
# "Sources of variation in nutrient intake ... Seoul metropolitan area", 178 M / 236 F, 20-65 y, four seasonal 3-day
# records, log-transformed, random-effects model. Table 3 within:between variance ratio (VR):
VR_SEOUL = {"M": {"energy": 3.12, "protein": 3.90, "fat": 4.26, "carbohydrate": 2.76},
            "F": {"energy": 2.47, "protein": 2.95, "fat": 3.39, "carbohydrate": 2.09}}
VR_SOURCE = dict(source="Br J Nutr 2013;110:2098 (doi 10.1017/S0007114513001554), Table 3 (VR = within/between)",
                 evidence_type="transferred",
                 note="dietary records (not 24-h recall); recording error is inside the within component (not separable); "
                      "VR for log-ratios of macronutrients is taken as the mean of the two nutrients' VR (transfer)")


def vr_alr(sex: str) -> tuple[float, float]:
    v = VR_SEOUL[sex]
    return (v["carbohydrate"] + v["fat"]) / 2.0, (v["protein"] + v["fat"]) / 2.0


def split_variance(total_var: float, R: float) -> tuple[float, float]:
    """sigma_b^2 = total/(1+R), sigma_w^2 = total R/(1+R)."""
    return total_var / (1.0 + R), total_var * R / (1.0 + R)


# ---------------------------------------------------------------- protein target feasibility
# IOM (2005) Dietary Reference Intakes for macronutrients: protein AMDR 10-35 % of energy for adults. Used only as a
# constraint on the executed protein of a Guidance protein target (constraint, not a behaviour estimate).
PROTEIN_AMDR_MAX = 0.35


def registry() -> list[dict]:
    """Machine-readable summary for parameter_registry / literature_dataset."""
    return [
        dict(name="PAL_total", old="pal_base 1.4/1.55/1.7 (scenario)", new=f"N({PAL_DLW['M']}) M, N({PAL_DLW['F']}) F, +-3 SD", **PAL_SOURCE),
        dict(name="session MET", old="net MET 2.5/3.5/5 (scenario)", new="gross 3.5 (02054) or 5.0 (02052) - MET_replaced 1.0", **MET_SOURCE),
        dict(name="minutes per set", old="2.5", new=f"{GS_MIN_PER_SET:.3f} + (rest-120)/60", **GYMSTREAK_SOURCE),
        dict(name="sets per exercise", old="uniform 2-4", new=str(SETS_PMF), **GYMSTREAK_SOURCE),
        dict(name="target reps", old="8", new="per sex x lift quantiles " + str(REPS_Q), **GYMSTREAK_SOURCE),
        dict(name="p_exec", old="0.88 + 0.08 z, [0.5, 0.98]", new=f"Beta(mean {P_EXEC_MEAN:.4f}, kappa {P_EXEC_KAPPA:.2f})", **EXEC_SOURCE),
        dict(name="sleep AR(1)", old="rho 0.4, SD 0.6 h", new=f"rho {SLEEP_RHO:.4f}, SD {SLEEP_SD_H:.3f} h", **SLEEP_SOURCE),
        dict(name="caffeine -> sleep", old="0.1 h per 100 mg after 14:00, subtracted daily", new="f_C(mg, h) minus f_C(habitual)", **CAF_SOURCE),
        dict(name="BIA SD", old="W 0.5, SMM 0.8, FM 1.5 kg", new=str({k: round(v, 3) for k, v in BIA_SD.items()}), **BIA_SOURCE),
        dict(name="strength decay", old="d = 0", new=f"lambda {DECAY_LAMBDA:.5f}/day after a {DECAY_GAP_DAYS}-day gap, S > S0", **DECAY_SOURCE),
        dict(name="intake within-person variance", old="AR rho 0.3, SD 10 %", new="sigma_w^2 = sigma_tot^2 VR/(1+VR) (log scale)", **VR_SOURCE),
    ]
