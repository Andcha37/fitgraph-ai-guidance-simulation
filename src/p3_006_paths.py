"""FG-P3-006 / FG-P4-004: effect paths E1-E9 (sleep, caffeine, protein, load, SMM -> performance and physiology).

Pre-registration: docs/validation_p3_006_prereg.md (committed before this file). Every function returns its neutral
element when the path is off or the person keeps the habitual state (difference-from-habitual principle).
The formulas are structural candidates of this study, NOT formulas of the cited papers. Source numbers are the papers'
reported contrasts; every conversion is written next to the number.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import ndtr, ndtri, expit, logit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL_FILE = os.path.join(ROOT, "calibration", "p3_006_paths.json")
LIFTS = ("bench", "squat", "deadlift")


# ================================================================== switches
@dataclass
class PathConfig:
    E1: str = "region"          # 'region' (Craven upper -1.63 / lower -3.42 %) | 'pooled' (-2.85) | 'pm' (-4.58) | 'off'
    E2_amp: float = 0.0         # UNIDENTIFIED: 0 reference; +-0.25 logit illustrative scenarios (Leota shape)
    E3: str = "off"             # UNIDENTIFIED for net accretion: 'off' (f_rec = 1) | 'saner_upper'
    E4_ei: str = "tasali_sym"   # 'tasali_sym' (+-1.5 h, habitual < 6.5 h; deviation D1 from the prereg) | 'tasali_ext' | 'off'
    E4_partition: bool = True   # Nedeltcheva-fitted xi_s
    E5: str = "on"              # 'on' (squat %, bench kg, deadlift 0) | 'deadlift_transfer' | 'off'
    E6: bool = True             # Morton-fitted alpha_P
    E7: bool = True             # Lopez/Currier load weights
    E8_a: float = 2.0 / 3.0     # 0 = prior structure; 1 = upper scenario
    # ---- FG-P3-007 additions (defaults = FG-P5-003 behaviour; PathConfig.p5_004() is the new reference)
    E2_liao: float = 0.0        # logit per h of the 2-night mean sleep deviation (Liao 2021: -0.12/h); 0 = off
    E4b_xi: str = "p3_006"      # 'p3_006' (Nedeltcheva-only xi_s 0.842) | 'p3_007' (joint Nedeltcheva + Wang, 0.717)
    E7_rir: bool = False        # Robinson 2024 RIR weight on the hypertrophy stimulus (per set, normalised at rir_target)
    E8_mref: str = "p_ref"      # M_ref at P_ref 1.4 g/kg (A) | 'habitual' (B: person's habitual protein via f_P)
    rir_ref: float = 2.0        # RIR of the reference prescription (normalisation of E7_rir)

    @staticmethod
    def off() -> "PathConfig":
        return PathConfig(E1="off", E2_amp=0.0, E3="off", E4_ei="off", E4_partition=False, E5="off", E6=False, E7=False, E8_a=0.0)

    @staticmethod
    def p5_004() -> "PathConfig":
        """FG-P3-007 reference (docs/validation_p3_007_prereg.md): estimates from calibration/p3_007_estimates.json."""
        return PathConfig(E5="deadlift_ferreira", E8_a=E8_A_HAT, E2_liao=LIAO_LOGIT_PER_H, E4b_xi="p3_007", E7_rir=True)

    def any_on(self) -> bool:
        return asdict(self) != asdict(PathConfig.off())


CAL7_FILE = os.path.join(os.path.dirname(CAL_FILE), "p3_007_estimates.json")
_CAL7 = json.load(open(CAL7_FILE)) if os.path.exists(CAL7_FILE) else None
E8_A_HAT = float(_CAL7["P2_E8"]["a_hat"]) if _CAL7 else 2.0 / 3.0            # Marques beta * M/S = 1.059
LIAO_LOGIT_PER_H = float(_CAL7["P5_E2"]["liao"]["coef_logit_per_h"]) if _CAL7 else 0.0   # -0.12
RIR_REL_SLOPE = float(_CAL7["P3_E7"]["Hypertrophy"]["rel_slope_per_RIR"]) if _CAL7 else 0.0  # -0.103 per RIR
DL_SQ_ES_RATIO = float(_CAL7["P4_E5"]["ratio_dl_sq_6"]) if _CAL7 else 0.0     # Ferreira 0.60 / 0.52


def load_calibration7() -> dict:
    if _CAL7 is None:
        raise FileNotFoundError("calibration/p3_007_estimates.json missing: run src/p3_007_calibration.py")
    return _CAL7


def load_calibration() -> dict:
    if not os.path.exists(CAL_FILE):
        raise FileNotFoundError("calibration/p3_006_paths.json missing: run src/p3_006_calibration.py")
    return json.load(open(CAL_FILE))


# ================================================================== E1: sleep -> acute available strength
# Craven et al. 2022 Sports Med 52:2669 (doi 10.1007/s40279-022-01706-y), PMC9584849, strength outcomes only:
# pooled -2.85 % (-4.47, -1.23), 66 outcomes, I2 62.2 %; Table 4 body region: upper -1.63 % (-3.30, 0.04),
# lower -3.42 % (-5.54, -1.31); Table 3 time of day: PM -4.58 % (-7.59, -1.58), AM -1.78 %.
# Inclusion: normal sleep > 6 h vs sleep loss <= 6 h (study-level contrast, transferred to a per-night step at 6 h).
# Per-hour-awake slope for strength overall -0.08 %/h (n.s.): no dose-response in hours -> a step is consistent.
CRAVEN = {"region": {"bench": -1.63, "squat": -3.42, "deadlift": -3.42}, "pooled": {l: -2.85 for l in LIFTS},
          "pm": {l: -4.58 for l in LIFTS}}
SLEEP_LOSS_H = 6.0


def pi_short(mu_h: float, sd_h: float) -> float:
    """Habitual probability of a night <= 6 h under N(mu, sd) (the person's own sleep distribution)."""
    if sd_h <= 0:
        return 1.0 if mu_h <= SLEEP_LOSS_H else 0.0
    return float(ndtr((SLEEP_LOSS_H - mu_h) / sd_h))


def q_sleep(h_prev: float, mu_h: float, sd_h: float, mode: str) -> np.ndarray:
    """Log contrast per lift, centred on the habitual expectation: E_hab[q] = 0."""
    if mode == "off":
        return np.zeros(3)
    e = CRAVEN[mode]
    ind = 1.0 if h_prev <= SLEEP_LOSS_H else 0.0
    pi = pi_short(mu_h, sd_h)
    return np.array([math.log(1.0 + e[l] / 100.0) * (ind - pi) for l in LIFTS])


# ================================================================== E2: sleep -> next-day execution (UNIDENTIFIED)
# Leota et al. 2024 (Sleep Advances abstract) / 2025 PNAS: within-person, 1-1.75 h shorter sleep -> more next-day exercise,
# larger loss -> less. No coefficient published -> amplitude a_E2 is a labelled scenario (reference 0).
def e2_shape(dev_h: float) -> float:
    """Piecewise-linear inverted-U in the sleep deviation (h, negative = shorter than habitual)."""
    if dev_h >= 0:
        return 0.0
    x = -dev_h
    if x <= 1.0:
        return x
    if x <= 1.75:
        return 1.0
    if x <= 2.5:
        return 1.0 - (x - 1.75) / 0.75
    if x <= 3.5:
        return -(x - 2.5)
    return -1.0


def p_exec_day(p_exec_i: float, h_prev: float, mu_h: float, amp: float) -> float:
    if amp == 0.0:
        return p_exec_i
    return float(expit(logit(p_exec_i) + amp * e2_shape(h_prev - mu_h)))


# ================================================================== E3: sleep -> recovery (UNIDENTIFIED; scenario only)
# Saner et al. 2020 J Physiol: 5 nights at 4 h TIB vs 8 h, MyoPS FSR SR 1.24 vs NS 1.53 %/d -> 0.810 (synthesis flux; net
# accretion not measured). 2024 habitual restriction + RT (doi 10.1055/s-0044-1787297): no clear adaptation difference.
SANER_RATIO = 1.24 / 1.53
SANER_LOSS_H = 4.0


def e3_expected_D(sd7: float) -> float:
    """E_hab[clip((mu - h)/4, 0, 1)] for h ~ N(mu, sd) (cap at 1 ignored: sd << 4 h)."""
    return sd7 * 0.3989422804014327 / SANER_LOSS_H


def f_rec(nights: list, mu_h: float, sd_h: float, mode: str) -> float:
    if mode == "off" or not nights:
        return 1.0
    D = float(np.mean([min(1.0, max(0.0, (mu_h - h) / SANER_LOSS_H)) for h in nights[-5:]]))
    k = 1.0 - SANER_RATIO
    return (1.0 - k * D) / (1.0 - k * e3_expected_D(sd_h))


# ================================================================== E4a: sleep -> energy intake
# Tasali et al. 2022 JAMA Intern Med (PMC8822469): 80 adults, BMI 25-29.9, habitual sleep < 6.5 h, 2 weeks:
# individual-change regression -162.3 kcal/d per h of sleep extension (-246.8, -77.7); extension +1.2 h (1.0, 1.4).
# Al Khatib et al. 2017: acute partial deprivation EI +385 kcal/d (252, 517) (plausibility bound for the restriction side).
TASALI_SLOPE = -162.3
TASALI_HAB_MAX = 6.5
TASALI_RANGE_H = 1.5
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)
_GH_W = _GH_W / _GH_W.sum()


def _f_ei(dev: float, mode: str) -> float:
    if mode == "tasali_ext":
        return TASALI_SLOPE * min(max(dev, 0.0), TASALI_RANGE_H)
    if mode == "tasali_sym":
        return TASALI_SLOPE * max(-TASALI_RANGE_H, min(dev, TASALI_RANGE_H))
    return 0.0


def dEI_sleep_kcal(h7_mean: float, mu_h: float, sd7: float, mode: str) -> float:
    """f(h7 - mu) - E_hab[f]; applies only to habitual short sleepers (Tasali population)."""
    if mode == "off" or mu_h >= TASALI_HAB_MAX:
        return 0.0
    ref = float(sum(w * _f_ei(sd7 * x, mode) for x, w in zip(_GH_X, _GH_W)))
    return _f_ei(h7_mean - mu_h, mode) - ref


# ================================================================== E4b: sleep -> energy partition (xi_s fitted)
def z_sleep(h7_mean: float, mu_h: float) -> float:
    return max(0.0, mu_h - h7_mean)


# ================================================================== E5: caffeine -> acute available strength
# Effective exposure (not a blood concentration): one-compartment oral Bateman function, ISSN 2021 (PMC7777221):
# half-life 4-6 h (5 h used), t_max 30-120 min (60 min used) -> k = ln2/5 per h, ka solved from t_max.
# Effects: Grgic & Mikulic 2017 squat 1RM +2.8 % (6 mg/kg, 60 min); 2020 meta-analysis bench 1RM +2.01 kg (0.20, 3.80);
# deadlift: no study -> 0 (UNIDENTIFIED), squat transfer as scenario. Plateau from 3 mg/kg (ISSN 2021 range 3-6 mg/kg;
# 2022 minimum-dose analysis <= 3 mg/kg effective); linear below 3 mg/kg (shape unidentified).
CAF_K = math.log(2.0) / 5.0


def _solve_ka(k: float, tmax: float = 1.0) -> float:
    lo, hi = k * 1.0001, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.log(mid / k) / (mid - k) > tmax:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


CAF_KA = _solve_ka(CAF_K)


def bateman(dose_mg_per_kg: float, dt_h: float) -> float:
    if dt_h <= 0 or dose_mg_per_kg <= 0:
        return 0.0
    return dose_mg_per_kg * CAF_KA / (CAF_KA - CAF_K) * (math.exp(-CAF_K * dt_h) - math.exp(-CAF_KA * dt_h))


C_STAR_3 = bateman(3.0, 1.0)
CAF_SQUAT = 2.8
CAF_BENCH_KG = 2.01


def c_star(events: list, t_session_h: float, W: float) -> float:
    """events: (hour of day, mg) of the same day; only events before the session count."""
    return float(sum(bateman(mg / W, t_session_h - h) for h, mg in events if h < t_session_h))


def q_caf_level(C: float, S_bench: float, mode: str) -> np.ndarray:
    if mode == "off":
        return np.zeros(3)
    phi = min(1.0, C / C_STAR_3)
    q_sq = math.log(1.0 + CAF_SQUAT / 100.0) * phi
    q_b = math.log(1.0 + CAF_BENCH_KG / S_bench) * phi
    if mode == "deadlift_transfer":
        q_d = q_sq
    elif mode == "deadlift_ferreira":             # FG-P3-007 P4: squat % x Ferreira ES ratio (6 mg/kg) = +3.23 %
        q_d = math.log(1.0 + CAF_SQUAT * DL_SQ_ES_RATIO / 100.0) * phi
    else:
        q_d = 0.0
    return np.array([q_b, q_sq, q_d])


def q_caf(C_today: float, C_hab: float, S_bench: float, mode: str) -> np.ndarray:
    return q_caf_level(C_today, S_bench, mode) - q_caf_level(C_hab, S_bench, mode)


# ================================================================== E6: protein -> accretion
# Morton et al. 2018 Br J Sports Med (PMC5867436): protein groups 1.4 -> 1.8 g/kg/d, controls 1.4; FFM +0.30 kg (0.09, 0.52)
# over 13 +- 8 weeks of RET; breakpoint 1.62 g/kg/d (DXA FFM). P_ref = 1.4 g/kg/d (Morton control intake; transferred as
# the protein intake of the k_M reference condition, so k_M is unchanged). alpha_P fitted in p3_006_calibration.
P_STAR = 1.62
P_REF = 1.4


def f_protein(P7: float, alpha: float) -> float:
    return math.exp(alpha * (min(P7, P_STAR) - min(P_REF, P_STAR)))


# ================================================================== E7: relative load -> strength stimulus
# Lopez et al. 2021 MSSE (PMC8126497) NMA, 1RM: high (>= 80 %) vs low (< 60 %) SMD 0.60, moderate (60-79 %) vs low 0.34.
# Anchor (low vs control) = mean of Currier 2023 low-load SMDs 1.07/1.23/1.07 = 1.123 (transfer). Ratios of SMD vs control
# taken as ratios of mean change (equal change SDs assumed): low 1.123/1.463 = 0.768, high 1.723/1.463 = 1.178.
# Category centres 0.45 / 0.70 / 0.875 (engineering interpolation, flat outside). Hypertrophy: no load weight (Lopez:
# no clear difference; compatible with null).
_WS_X = np.array([0.45, 0.70, 0.875])
_WS_Y = np.array([1.123 / 1.463, 1.0, 1.723 / 1.463])


def w_load(rel: float) -> float:
    return float(np.interp(rel, _WS_X, _WS_Y))


# ================================================================== E2 (FG-P3-007): Liao 2021 linear logit
def p_exec_liao(p_exec_i: float, h2_mean: float, mu_h: float, coef_per_h: float) -> float:
    """Within-person 2-night mean sleep deviation -> next-day execution (transport PA -> planned RT session)."""
    if coef_per_h == 0.0:
        return p_exec_i
    return float(expit(logit(p_exec_i) + coef_per_h * (h2_mean - mu_h)))


# ================================================================== E7 (FG-P3-007): proximity to failure -> hypertrophy
def f_rir(rir: float | None, rir_ref: float) -> float:
    """Robinson 2024 meta-regression: fractional change of hypertrophy per 1 RIR (-0.103), as exp(b (RIR - RIR_ref)).
    Sets without an RIR (no latent capacity) keep weight 1."""
    if rir is None:
        return 1.0
    return math.exp(RIR_REL_SLOPE * (rir - rir_ref))


# ================================================================== E8: SMM -> strength (b_N joint with a)
def kappa_ref(M0: float, k_M: float, tau_M: float | None, c_week: float, weeks: int = 52) -> float:
    """LS slope of ln(M_ref/M0) on ln((w+c)/c), w = 1..52, M_ref = M0 + 7 k_M tau (1 - e^{-w/tau}) (H-only reference)."""
    if not tau_M:
        return 0.0
    w = np.arange(1, weeks + 1, dtype=float)
    x = np.log((w + c_week) / c_week)
    y = np.log(1.0 + 7.0 * k_M * tau_M * (1.0 - np.exp(-w / tau_M)) / M0)
    return float((x @ y) / (x @ x))


# ================================================================== registry
def registry() -> list[dict]:
    return [
        dict(id="E1", source_var="sleep h_{t-1}", outcome="A_j (session)", lag="previous night", mediator="reps/RIR -> load, V_eff",
             evidence="Craven 2022 Sports Med doi 10.1007/s40279-022-01706-y, Tables 2-4", population="25 studies, 289 adults, mostly young men",
             protocol="acute deprivation/restriction <= 6 h vs > 6 h", measurement="1RM / MVC",
             effect="pooled -2.85 % (-4.47,-1.23); upper -1.63; lower -3.42; PM -4.58", parameter="e_j, step at 6 h, centred on pi_i",
             evidence_type="transferred", identifiability="partly identified", status="implemented; scenarios pooled/PM/off"),
        dict(id="E1-reps", source_var="sleep", outcome="reps", evidence="Craven 2022 strength-endurance -9.85 % (-19.6,-0.13), I2 85.4 %, 5 studies",
             parameter="residual after A (not added)", evidence_type="excluded", identifiability="UNIDENTIFIED", status="implied rep change reported"),
        dict(id="E2", source_var="sleep deviation", outcome="P(exec | planned)", lag="next day",
             evidence="Leota 2024 abstract; Leota 2025 PNAS (between-person MVPA)", effect="no published coefficient",
             parameter="a_E2 (logit) x Leota shape", evidence_type="scenario", identifiability="UNIDENTIFIED", status="reference 0; +-0.25 scenarios"),
        dict(id="E3", source_var="5-night sleep history", outcome="H", evidence="Saner 2020 J Physiol FSR 1.24 vs 1.53 %/d; 2024 RT study null-ish",
             parameter="f_rec", evidence_type="scenario", identifiability="UNIDENTIFIED (flux != net accretion)", status="reference 1; Saner upper bound"),
        dict(id="E4a", source_var="7-day mean sleep", outcome="EI", evidence="Tasali 2022 JAMA IM -162.3 kcal/d/h (-246.8,-77.7); Al Khatib 2017 +385",
             population="BMI 25-29.9, habitual < 6.5 h, 2 weeks", parameter="slope, extension side, cap 1.5 h, centred",
             evidence_type="transferred", identifiability="partly identified", status="implemented; symmetric scenario"),
        dict(id="E4b", source_var="sleep shortfall Z", outcome="energy partition p*", evidence="Nedeltcheva 2010 Ann Intern Med, PMC2951287",
             population="10 overweight adults, 14 d CR", parameter="xi_s (logit shift during deficit)", evidence_type="locally_fitted",
             identifiability="1 parameter / 3 contrasts", status="implemented"),
        dict(id="E5", source_var="caffeine events before session", outcome="A_j", evidence="Grgic & Mikulic 2017 squat +2.8 %; 2020 MA bench +2.01 kg; ISSN 2021 PK",
             parameter="Bateman C*, plateau at 3 mg/kg, centred on habitual", evidence_type="transferred",
             identifiability="squat/bench partly identified; deadlift UNIDENTIFIED", status="implemented; deadlift transfer scenario"),
        dict(id="E6", source_var="7-day mean protein g/kg", outcome="H", evidence="Morton 2018 BJSM FFM +0.30 kg, breakpoint 1.62; Tagawa 2021 (out of sample)",
             parameter="alpha_P (exp form), P_ref 1.4", evidence_type="locally_fitted", identifiability="1 parameter / 1 target per tau_M", status="implemented"),
        dict(id="E7", source_var="relative load w/A per set", outcome="V_eff -> g", evidence="Lopez 2021 MSSE NMA; Currier 2023 anchor",
             parameter="w_s(l) piecewise", evidence_type="transferred", identifiability="partly identified (anchor)", status="implemented; hypertrophy weight 1"),
        dict(id="E8", source_var="M'/M", outcome="S'", evidence="geometric scaling force ~ CSA; Balshaw 2017 r = .46 (not a coefficient)",
             parameter="a = 2/3, b_N = beta - a kappa", evidence_type="transferred", identifiability="a not identified from change-on-change", status="implemented; a = 0/1 scenarios"),
        dict(id="E9", source_var="caffeine -> sleep -> E1-E4", outcome="all Y", evidence="Gardiner 2025 f_C + the above", parameter="none new",
             evidence_type="constraint", identifiability="-", status="integration tests and path trace"),
    ]
