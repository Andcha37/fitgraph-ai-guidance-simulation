"""FG-P4-002: behaviour as explicit conditional kernels that react to observed information, with FitGraph events.

    U_base ~ pi_0(. | C, H, E)                  person's own weekly plan (both worlds)
    U_self ~ pi_A(. | U_base, I, H, E)          reaction to Analytics I (both worlds, same history -> same I, same draws)
    D      ~ P_D(. | Gd, H, E, C)               decision on each Guidance item (world B only)
    J      ~ P_J(. | D, Gd, H, E)               degree of adoption in [0, 1]
    U_plan ~ K(. | U_self, D, J, Gd, H, E)      numeric: u_plan = (1-J) u_self + J u_target; discrete: randomised
    U_act  ~ K_exec(. | U_plan, X, E)           execution (both worlds, same kernel; X only limits feasibility)
Rejection, no response or non-execution return U_self. Missing or failed recommendations have no effect (reason
stored). Recommendation effects never enter the physiological RHS directly: only executed behaviour does.

Every number marked L3 is a scenario value for engineering tests and sensitivity analysis, not an estimate.
The pre-existing behaviour_joint.py (trained = max(u_self, by_G)) is kept for regression tests only.

Common random numbers: crn.u(key...) is a hash of (seed, person, replicate, stream, day, slot, index); the same key
gives the same uniform in A and B whatever happened before (B7).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from scipy.special import ndtri

import observation_model as om

BEH7_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration", "p4_005_behaviour.json")
import p3_005_params as pp

LIFTS = ("bench", "squat", "deadlift")
T0 = datetime(2027, 1, 4)          # a Monday; simulation clock origin (artificial)


# ------------------------------------------------------------------ CRN
class CRN:
    def __init__(self, seed: int, person: int, replicate: int = 0):
        self.prefix = struct.pack("<qqq", seed, person, replicate)

    def u(self, stream: str, *key) -> float:
        h = hashlib.blake2b(self.prefix + stream.encode() + b"|" + repr(key).encode(), digest_size=8).digest()
        return (int.from_bytes(h, "little") + 0.5) / 2.0 ** 64

    def z(self, stream: str, *key) -> float:
        return float(ndtri(self.u(stream, *key)))

    def cat(self, probs, stream: str, *key) -> int:
        p = np.asarray(probs, float)
        if abs(p.sum() - 1.0) > 1e-12 or np.any(p < 0):
            raise ValueError("probabilities must be >= 0 and sum to 1")
        return int(np.searchsorted(np.cumsum(p), self.u(stream, *key) * p.sum(), side="right").clip(0, len(p) - 1))

    def beta(self, a: float, b: float, stream: str, *key) -> float:
        from scipy.stats import beta as B
        return float(B.ppf(self.u(stream, *key), a, b))


# ------------------------------------------------------------------ exercise catalogue (FitGraph-like; L3 mapping)
# direct: the exercise is the assessed lift. indirect: counted 0.5 (Pelland 'fractional') for that lift.
EXERCISES = {
    "barbell_bench_press": dict(lift="bench", role="direct", upper=True),
    "barbell_back_squat": dict(lift="squat", role="direct", upper=False),
    "barbell_deadlift": dict(lift="deadlift", role="direct", upper=False),
    "incline_dumbbell_press": dict(lift="bench", role="indirect", upper=True),
    "machine_chest_press": dict(lift="bench", role="indirect", upper=True),
    "leg_press": dict(lift="squat", role="indirect", upper=False),
    "romanian_deadlift": dict(lift="deadlift", role="indirect", upper=False),
    "lat_pulldown": dict(lift=None, role="none", upper=True),
    "seated_cable_row": dict(lift=None, role="none", upper=True),
    "shoulder_press": dict(lift="bench", role="indirect", upper=True),
    "leg_curl": dict(lift=None, role="none", upper=False),
    "leg_extension": dict(lift=None, role="none", upper=False),
}
# FitGraph exercises outside the simulator's base catalogue: only reachable through a Guidance "add exercise" target.
# Kept separate so that trait draws (accessory pool) of existing persons do not change. Non-big-three exercises are
# never forced into the big three: indirect = 0.5 fractional set for the related lift, none = no lift exposure.
EXTRA_EXERCISES = {
    "dumbbell_bench_press": dict(lift="bench", role="indirect", upper=True),
    "incline_barbell_press": dict(lift="bench", role="indirect", upper=True),
    "dumbbell_shoulder_press": dict(lift="bench", role="indirect", upper=True),
    "overhead_press": dict(lift="bench", role="indirect", upper=True),
    "cable_fly": dict(lift=None, role="none", upper=True),
    "push_up": dict(lift=None, role="none", upper=True, bodyweight=True),
    "lateral_raise": dict(lift=None, role="none", upper=True),
    "pull_up": dict(lift=None, role="none", upper=True, bodyweight=True),
    "barbell_row": dict(lift=None, role="none", upper=True),
    "barbell_curl": dict(lift=None, role="none", upper=True),
    "triceps_pushdown": dict(lift=None, role="none", upper=True),
    "calf_raise": dict(lift=None, role="none", upper=False),
    "plank": dict(lift=None, role="none", upper=False, bodyweight=True),
}
ALL_EXERCISES = {**EXERCISES, **EXTRA_EXERCISES}
N_MUSCLE_GROUPS = 6   # L3: V_M = total working sets per week / 6


# ------------------------------------------------------------------ parameters
# FG-P4-003: sourced values come from p3_005_params (source, population, evidence_type there). Values kept from the
# earlier version without a source are marked L3 (scenario) and are varied in the sensitivity grid.
@dataclass
class BehaviourParamsV2:
    # base behaviour pi_0
    plan_from_executed_n0: bool = True                # n0 (KNHANES: days trained in the last 7 days) is EXECUTED
                                                      # frequency; planned days = n0 / p_exec (randomised rounding,
                                                      # capped at 7; shortfall reported). False = legacy (n0 planned).
    p_week_shift: tuple = (0.0, 1.0, 0.0)             # legacy +-1 week shift (L3, no source; excluded by default)
    p_do_lift: tuple = (0.8, 0.7, 0.5)                # L3: GymStreak exercise shares have another denominator (not usable)
    accessory_share: float = 0.45                     # L3 (R2 reference: calibrated to GymStreak q1, fg_r2_estimates.json)
    sets_source: str = "gymstreak"                    # sets per exercise: GymStreak q4 pmf | 'legacy' uniform 2-4
    sets_range: tuple = (2, 4)                        # legacy only
    target_reps: int = 8                              # legacy only; default reps come from GymStreak b2 quantiles
    reps_source: str = "gymstreak"
    rir_target: int = 2                               # L3 (no population data on RIR targets)
    load_progression: str = "acsm_rir"               # 'acsm_rir': ACSM 2009 2-10 % increase when the recorded RIR is
                                                      # above target (2 % per extra rep, at least one 2.5 kg step);
                                                      # 'reps' / 'rir': legacy rules (FG-P5-001a/b)
    exec_model: str = "beta"                          # p_exec ~ Beta(Cox 2025 mean, kappa) | 'legacy' 0.88 + 0.08 z
    p_exec_mean: float = pp.P_EXEC_MEAN
    p_exec_kappa: float = pp.P_EXEC_KAPPA
    p_exec_base: float = 0.88                         # legacy only
    c3_initial_constraint: bool = False               # R6-C C3: p_exec | n0 ~ Beta truncated to [n0/7, 1] (keep a feasible draw,
                                                      # else inverse-CDF redraw); False = existing independent draw
    sleep_short_penalty: float = 0.0                  # L3 scenario 0.10 (legacy); no direct evidence (directive 13.4B)
    intake_ar_rho: float = 0.3                        # L3: day-to-day autocorrelation not identified (scenario)
    intake_sd_source: str = "vr"                      # within-person SD from N1 total variance x Seoul VR | 'legacy'
    intake_ar_sd: float = 0.10                        # legacy only
    sleep_ar_rho: float = pp.SLEEP_RHO                # Messman 2022 actigraphy iSD/RMSSD
    sleep_ar_sd_h: float = pp.SLEEP_SD_H
    caffeine_day_sd: float = 0.3                      # L3: day-to-day variation of habitual mg (not identified)
    caffeine_sleep_mode: str = "piecewise"              # Gardiner 2025 f_C(mg, h): 'linear' | 'threshold100' | 'legacy'
    late_caffeine_sleep_h_per_100mg: float = 0.10     # legacy only
    met_replaced: float = pp.MET_REPLACED
    met_vigorous: bool = False                        # sensitivity: 02050 for every session
    net_met: float = 3.5                              # legacy only
    min_per_set: float = 2.5                          # legacy only (GymStreak 2.69 min incl. rest is used)
    log_prob: float = 1.0                             # complete recording (reference); 0.95 = missing-record sensitivity
    decay: bool = True                                # Ogasawara 2013 lambda after a 7-day gap (S > S0); False = d = 0
    decay_mode: str = "rhs"                           # FG-P3-006: 'rhs' (lambda S(t) inside the RHS, soft floor) | 'legacy_fixed'
    decay_lambda: float = pp.DECAY_LAMBDA_V2          # FG-P3-006 refit with the engine gap rule | pp.DECAY_LAMBDA (legacy)
    decay_floor: str = "all"                          # S0 floor for every lift | 'untrained_only' (no floor for habitual lifts)
    met_older: bool = True                            # FG-P3-006: Older Adult Compendium MET60 for 60-64 y
    # Analytics response pi_A (both worlds)
    psi_A: float = 0.3
    pi_A_rule: str = "deficit"                        # 'deficit' (R2) | 'any' (R3) | 'discrepancy' (R4) | 'exec_gap' (R5)
    session_inclusion: float = 1.0                    # R3: P(a repertoire exercise is performed in a session); 1.0 = every session (R2)
    pi_A_coast: bool = True                           # R5 scenario switch: False = no 'above own plan -> remove a day' branch
    psi_A_sleep: float | None = None                  # R4: probability of the sleep self-reaction; None = psi_A (R2/R3: transferred from frequency)
    theta_up: float = 0.0                             # S1 (rule 'revision'): P(planned frequency +1 | recorded >= planned), Theobald 2025
    theta_down: float = 0.0                           # S1: P(planned frequency -1 | shortfall d) = theta_down * min(1, |d|)
    # Guidance decision P_D: accept, later, modify, no_response, reject  (Oba 2025 shares as the reference scenario;
    # 'remainder' = no response, NOT rejection)
    pD: tuple = (0.275, 0.448, 0.102, 0.175, 0.0)
    habituation: float = 0.0                          # accept/later odds multiplied by exp(-h * n_prior_items)
    p_exec_accept: float = 0.52
    p_exec_later: float = 0.25
    J_mean: float = 0.7                               # adoption degree given execution (Beta mean)
    J_conc: float = 6.0
    modify_factor: float = 0.5
    null_effect: bool = False                         # J == 0 always (null scenario)
    inappropriate_share: float = 0.0                  # mock Guidance emits infeasible/unsuitable items
    # ---- FG-P4-005 additions (defaults = FG-P5-003 behaviour; p5_004_behaviour() gives the new reference)
    kernel_mode: str = "decomposed"                   # | 'effective': per-domain effective kernel E[J_eff] = J_eff_domain
    J_eff_domain: tuple = ()                          # ((domain, J_eff), ...) identified domains; others stay decomposed
    habituation_scope: str = "all"                    # 'all' (prior items of any domain) | 'domain' (same domain only)
    carry_rho: float = 0.0                            # weekly retention of an executed change without a new item (B3)
    log_dropout_scale_wk: float = 0.0                 # Weibull scale of app-logging stop (weeks); 0 = complete logging
    log_dropout_shape: float = 1.0
    habituation_zero_day: float = 37.5                # 'time_linear' scope: HeartSteps effect reaches 0 at day 37.5


def p5_004_behaviour() -> dict:
    """FG-P4-005 reference overrides (calibration/p4_005_behaviour.json; docs/validation_p3_007_prereg.md B1-B6)."""
    c = json.load(open(BEH7_FILE))
    return dict(kernel_mode="effective", habituation=float(c["B2_habituation"]["h_per_item"]), habituation_scope="domain",
                J_eff_domain=(("sessions", float(c["B1_sessions"]["J_eff"])), ("sleep", float(c["B6"]["sleep"]["J_eff"])),
                              ("caffeine", float(c["B6"]["caffeine"]["J_eff"]))),
                carry_rho=float(c["B3_carry"]["rho_week"]), psi_A=float(c["B4_psiA"]["psi_A"]),
                log_dropout_scale_wk=float(c["B5_logging"]["scale_weeks"]["intermediate"]), log_dropout_shape=float(c["B5_logging"]["shape"]))


SCENARIOS = {
    "null": dict(null_effect=True),
    "low": dict(p_exec_accept=0.30, p_exec_later=0.10, J_mean=0.5),
    "mid": dict(),
    "high": dict(p_exec_accept=0.80, p_exec_later=0.50, J_mean=0.9),
    "habituation": dict(habituation=0.02),
    "inappropriate": dict(inappropriate_share=0.5),
}


def params_for(scenario: str, **over) -> BehaviourParamsV2:
    return BehaviourParamsV2(**{**SCENARIOS[scenario], **over})


# ------------------------------------------------------------------ observation store with access log (B5)
class ObservedStore:
    """Recorded (observed) events. Decisions query with `before`; the latest timestamp read is logged."""

    def __init__(self):
        self.rows: dict[str, list[dict]] = {k: [] for k in ("WorkoutSession", "WorkoutSet", "Meal", "SleepRecord",
                                                            "CaffeineIntake", "BodyMeasurement", "DayStatus")}
        self.access_log: list[tuple[datetime, datetime]] = []

    def add(self, table: str, row: dict):
        self.rows[table].append(row)

    def query(self, table: str, before: datetime, after: datetime | None = None, ts_field: str | None = None):
        f = ts_field or TS_FIELD[table]
        out = [r for r in self.rows[table] if r[f] < before and (after is None or r[f] >= after)]
        mx = max((r[f] for r in out), default=None)
        if mx is not None:
            self.access_log.append((before, mx))
        return out


TS_FIELD = {"WorkoutSession": "started_at", "WorkoutSet": "performed_at", "Meal": "eaten_at", "SleepRecord": "sleep_end",
            "CaffeineIntake": "consumed_at", "BodyMeasurement": "measured_at", "DayStatus": "ts"}


# ------------------------------------------------------------------ person traits (between-person; common to A/B)
@dataclass
class PersonTraits:
    pid: str
    sex: str
    age: float
    height_cm: float
    n0: int                                  # base sessions per week (generator: rt_days_label), 1..7
    lifts_done: tuple
    sets_per_ex: int
    accessories: tuple
    sleep_mean_h: float
    bedtime_h: float                         # clock hour (e.g. 23.5)
    caffeine_mg: float                       # habitual template from one observed day (L3 transfer; not usual intake)
    caffeine_times_h: tuple
    carb_share: float
    protein_share: float
    fat_share: float
    z_reps: dict                             # Nuzzo between-person score per lift
    p_exec: float
    meal_n: int
    reps_target: dict = field(default_factory=dict)   # lift or 'other' -> habitual target reps (GymStreak quantiles)
    intake_w_sd: tuple = (0.10, 0.0, 0.0)             # within-person SD of (log E, alr C/F, alr P/F)
    composition_status: str = "legacy_fixed"
    n_plan_mean: float = float("nan")                 # n0 / p_exec (planned days per week), before the 7-day cap
    plan_shortfall: float = 0.0                       # n0 - 7 p_exec when n0 / p_exec > 7 (cannot be reached)
    p_exec_redrawn: bool = False                      # R6-C C3: p_exec was redrawn from the truncated law (first draw < n0/7)


def make_traits(row: dict, crn: CRN, p: BehaviourParamsV2) -> PersonTraits:
    n0_raw = str(row.get("rt_days_label", "3"))
    digits = "".join(ch for ch in n0_raw if ch.isdigit())
    n0 = int(digits[0]) if digits else 3
    if not 1 <= n0 <= 7:
        raise ValueError(f"rt_days_label {n0_raw!r} outside 1..7")
    lifts = tuple(l for i, l in enumerate(LIFTS) if crn.u("trait", "do_lift", l) < p.p_do_lift[i])
    acc_pool = [e for e, v in EXERCISES.items() if v["role"] != "direct"]
    acc = tuple(e for e in acc_pool if crn.u("trait", "acc", e) < p.accessory_share)
    if not lifts and not acc:
        acc = ("leg_press",)
    if p.sets_source == "gymstreak":
        sets = pp.draw_sets(crn.u("trait", "sets"))
    else:
        sets = p.sets_range[0] + int(crn.u("trait", "sets") * (p.sets_range[1] - p.sets_range[0] + 1))
    caf_total = row.get("caf_day_total_mg")
    caf_total = 0.0 if caf_total is None or not np.isfinite(caf_total) else float(caf_total)
    events = row.get("caf_day_events")
    times = ()
    if caf_total > 0:
        import json as _j
        ev = _j.loads(events) if isinstance(events, str) else (events or [])
        # R6-C F2: an event whose hour is present but empty (None / not finite) is missing data; it used to crash with a
        # TypeError. It is reported as a setup failure (MissingInput), never filled with a value.
        for e in ev:
            if isinstance(e, dict) and "hour" in e and (e["hour"] is None or not np.isfinite(float(e["hour"]))):
                raise MissingInput("caffeine_event_hour_missing")
        times = tuple(float(e.get("hour", 9.0)) if isinstance(e, dict) else 9.0 for e in ev) or (9.0,)
    sex = "M" if int(row["sex"]) == 1 else "F"
    # ---- composition (F2): usual shares from the generator's N1 model; never a fixed share, never 0
    shares = [row.get(f"N_usual_share_{k}") for k in ("C", "P", "F")]
    if p.intake_sd_source == "legacy":
        comp, wsd, cstat = (0.55, 0.15, 0.30), (p.intake_ar_sd, 0.0, 0.0), "legacy_fixed"
    elif all(v is not None and np.isfinite(v) and v > 0 for v in shares) and all(
            row.get(c) is not None and np.isfinite(row.get(c)) for c in ("N_w_sd_logE", "N_w_sd_alrC", "N_w_sd_alrP")):
        comp = tuple(float(v) for v in shares)
        wsd = tuple(float(row[c]) for c in ("N_w_sd_logE", "N_w_sd_alrC", "N_w_sd_alrP"))
        cstat = "n1_usual"
    else:
        comp, wsd, cstat = (float("nan"),) * 3, (float("nan"),) * 3, "composition_missing"
    # ---- execution probability (Cox 2025 Beta) and planned days from executed n0 (F3)
    redrawn = False
    if p.exec_model == "beta":
        a = p.p_exec_mean * p.p_exec_kappa
        pex = crn.beta(a, p.p_exec_kappa - a, "trait", "pexec_beta")
        if p.c3_initial_constraint and p.plan_from_executed_n0 and pex < n0 / 7.0:
            pex, redrawn = p_exec_truncated(a, p.p_exec_kappa - a, n0, crn.u("trait", "pexec_c3")), True
    else:
        pex = min(0.98, max(0.5, p.p_exec_base + 0.08 * crn.z("trait", "pexec")))
    n_plan = n0 / pex if p.plan_from_executed_n0 else float(n0)
    if p.c3_initial_constraint and n_plan > 7.0 + 1e-12:
        raise ValueError("C3: planned days above 7 after the conditional draw")
    reps = {l: (pp.draw_reps(sex, l, crn.u("trait", "reps", l)) if p.reps_source == "gymstreak" else p.target_reps) for l in (*LIFTS, "other")}
    return PersonTraits(
        pid=str(row["pid"]), sex=sex, age=float(row["age"]), height_cm=float(row["HE_ht"]), n0=n0, lifts_done=lifts,
        sets_per_ex=sets, accessories=acc, sleep_mean_h=float(row.get("SLP_WEEK", 7.0)),
        bedtime_h=23.0 + 1.5 * crn.u("trait", "bedtime"), caffeine_mg=caf_total, caffeine_times_h=times,
        carb_share=comp[0], protein_share=comp[1], fat_share=comp[2],
        z_reps={l: crn.z("trait", "zreps", l) for l in LIFTS},
        p_exec=pex, meal_n=3 + (1 if crn.u("trait", "snack") < 0.4 else 0),
        reps_target=reps, intake_w_sd=wsd, composition_status=cstat, n_plan_mean=n_plan,
        plan_shortfall=max(0.0, n0 - 7 * pex) if p.plan_from_executed_n0 else 0.0, p_exec_redrawn=redrawn)


class MissingInput(ValueError):
    """A required input of the person row is missing; setup reports it as a failure (R6-C F2)."""


def p_exec_truncated(a: float, b: float, n0: int, u: float) -> float:
    """R6-C C3: draw from Beta(a, b) truncated to [n0/7, 1] by inverse CDF with the uniform u (n0 = 7 -> 1, degenerate)."""
    lo = n0 / 7.0
    if lo >= 1.0:
        return 1.0
    from scipy.stats import beta as B
    F = float(B.cdf(lo, a, b))
    v = float(B.ppf(F + u * (1.0 - F), a, b))
    return min(1.0, max(lo, v))


# ------------------------------------------------------------------ weekly plan structures
@dataclass
class WeekPlan:
    train_days: list                         # weekday indices 0..6
    sets: dict                               # exercise -> sets per session
    energy_rel: float = 0.0                  # relative change of daily energy intake vs habitual
    protein_mix: tuple | None = None         # (J, target g/kg); None = habitual share
    protein_energy: str | None = None        # R4: energy condition of the protein item ('isocaloric' | 'additive' | None = not stated)
    energy_item: bool = False                # R4: an energy item changed this week's energy target (protein moves inside it)
    protein_dir: int = 1                     # R4: +1 'increase' item = target is a lower bound (intake above it is kept); -1 upper bound
    sleep_shift_min: float = 0.0             # + = earlier bedtime (longer sleep)
    caffeine_rel: float = 0.0                # relative change of daily caffeine
    caffeine_latest_h: float | None = None   # move caffeine before this hour
    load_rel: dict = field(default_factory=dict)   # lift ('bench'...) or simulator exercise slug -> relative load change
    load_abs: dict = field(default_factory=dict)   # simulator exercise slug -> (J, target kg): executed = (1-J) own + J target
    reps_target: dict = field(default_factory=dict)   # simulator exercise slug -> target reps per working set
    rest_s: dict = field(default_factory=dict)        # simulator exercise slug -> rest between sets (s)
    exec_gap_close: float = 0.0              # R5 (rule 'exec_gap'): share of the execution shortfall (1 - p_exec) closed this week
    load_fixed: dict = field(default_factory=dict)  # R6-C C1: exercise slug -> Guidance load (kg) held for every working set of the week
    protein_bw: float | None = None          # R6-C C2: recorded weight (kg) converting the g/kg target of the week; None = BW0 (existing)
    source: dict = field(default_factory=dict)


def spread_days(n: int, offset: int) -> list:
    if n >= 7:
        return list(range(7))
    step = 7.0 / n
    return sorted({int((offset + round(i * step)) % 7) for i in range(n)}) if n > 0 else []


def base_plan(tr: PersonTraits, week: int, crn: CRN, p: BehaviourParamsV2) -> WeekPlan:
    """pi_0: the person's own plan for the week.

    plan_from_executed_n0 (default): planned days n_w = floor(n0/p_exec) or +1 with probability equal to the fractional
    part (E[n_w] = n0/p_exec, so E[executed] = n0), capped at 7. Legacy: n0 -1/0/+1 shift."""
    if p.plan_from_executed_n0:
        x = min(7.0, tr.n_plan_mean)
        n = _round_random(x, crn.u("base", week, "n_week"))
        n = min(7, max(1, n))
    else:
        cand = [tr.n0 - 1, tr.n0, tr.n0 + 1]
        probs = np.array([q if 1 <= c <= 7 else 0.0 for c, q in zip(cand, p.p_week_shift)])
        probs = probs / probs.sum()
        n = cand[crn.cat(probs, "base", week, "n_week")]
    days = spread_days(n, int(crn.u("base", week, "offset") * 7))
    sets = {f"barbell_{'bench_press' if l == 'bench' else 'back_squat' if l == 'squat' else 'deadlift'}": tr.sets_per_ex for l in tr.lifts_done}
    legacy = p.sets_source != "gymstreak"
    for a in tr.accessories:
        sets[a] = max(1, tr.sets_per_ex - 1) if legacy else tr.sets_per_ex
    reps = {ex: tr.reps_target.get(ALL_EXERCISES[ex]["lift"] if ALL_EXERCISES[ex]["role"] == "direct" else "other", p.target_reps)
            for ex in sets} if tr.reps_target else {}
    return WeekPlan(train_days=days, sets=sets, reps_target=reps, source={"layer": "base"})


# ------------------------------------------------------------------ Analytics I (mock; test-only) from observations only
def mock_analytics(store: ObservedStore, now: datetime, bw_ref: float) -> dict:
    w0 = now - timedelta(days=7)
    w4 = now - timedelta(days=28)
    sess = store.query("WorkoutSession", now, w4)
    sets = store.query("WorkoutSet", now, w4)
    sleep = store.query("SleepRecord", now, w0)
    caf = store.query("CaffeineIntake", now, w0)
    meals = store.query("Meal", now, w0)
    body = store.query("BodyMeasurement", now, w4)
    sess_wk = len([s for s in sess if s["started_at"] >= w0])
    vol = {}
    for l in LIFTS:
        vol[l] = sum(1.0 if ALL_EXERCISES[s["exercise"]]["role"] == "direct" else 0.5 for s in sets
                     if s["performed_at"] >= w0 and ALL_EXERCISES[s["exercise"]]["lift"] == l and s["set_type"] == "working")
    e1 = {}
    for l in LIFTS:
        wk = []
        for k in range(4):
            a, b = now - timedelta(days=7 * (k + 1)), now - timedelta(days=7 * k)
            ss = [s for s in sets if a <= s["performed_at"] < b and ALL_EXERCISES[s["exercise"]]["lift"] == l
                  and ALL_EXERCISES[s["exercise"]]["role"] == "direct"]
            wk.append(om.weekly_best_e1rm([dict(set_type=s["set_type"], weight_kg=s["weight_kg"], reps=s["reps"]) for s in ss]))
        e1[l] = wk[::-1]
    def slope(v):
        pts = [(i, x) for i, x in enumerate(v) if x is not None]
        if len(pts) < 2:
            return None
        x, y = np.array(pts).T
        return float(np.polyfit(x, y, 1)[0])
    wts = sorted((b["measured_at"], b["weight_kg"]) for b in body if b["weight_kg"] is not None)
    wtrend = None
    if len(wts) >= 2:
        t = np.array([(a - wts[0][0]).days / 7.0 for a, _ in wts])
        if t[-1] > 0:
            wtrend = float(np.polyfit(t, [w for _, w in wts], 1)[0])
    days_meal = {m["eaten_at"].date() for m in meals}
    prot = sum(m["protein_g"] for m in meals) / max(1, len(days_meal)) / bw_ref if meals else None
    sleep_h = float(np.mean([s["total_sleep_min"] for s in sleep]) / 60.0) if sleep else None
    late = [c for c in caf if c["consumed_at"].hour >= 14]
    days_caf = max(1, len({c["consumed_at"].date() for c in caf})) if caf else 1
    n_weeks = max(1, min(4, (now - T0).days // 7))      # weeks of history actually available (was always 4: biased low)
    return dict(source="mock_test_only", sessions_last_week=sess_wk, sessions_4wk_mean=len(sess) / n_weeks, fractional_sets_last_week=vol,
                e1rm_weekly=e1, e1rm_slope_per_week={l: slope(e1[l]) for l in LIFTS}, weight_trend_kg_per_week=wtrend,
                protein_g_per_kg=prot, sleep_mean_h=sleep_h, caffeine_mg_per_day=(sum(c["caffeine_mg"] or 0 for c in caf) / 7.0) if caf else 0.0,
                late_caffeine_events=len(late), n_days_logged_meals=len(days_meal))


# ------------------------------------------------------------------ Insight contract (F1): what pi_A may read
INSIGHT_FEATURES = ("sessions_4wk_mean", "sleep_mean_h")


def insight_from_mock(I: dict | None) -> dict:
    if I is None:
        return dict(source="mock_test_only", status="missing", sessions_4wk_mean=None, sleep_mean_h=None)
    return dict(source="mock_test_only", status="valid", sessions_4wk_mean=I["sessions_4wk_mean"], sleep_mean_h=I["sleep_mean_h"])


def insight_from_evidence(ev: dict | None, error: str | None = None) -> dict:
    """Structured Insight from the real FitGraph `build_training_evidence` output (no mock fallback).

    sessions_4wk_mean: mean `sessions` over the last (up to 4) complete weeks of analyses.training_volume.results.weeks
    sleep_mean_h:      analyses.sleep_records.results.sleep_avg_min_7d / 60 (None when no sleep record in 7 days)
    status: error (exception), missing (no evidence), insufficient (no complete week with records), valid."""
    base = dict(source="fitgraph_analytics", sessions_4wk_mean=None, sleep_mean_h=None)
    if error is not None:
        return dict(base, status="error", error=str(error)[:200])
    if not ev:
        return dict(base, status="missing")
    an = ev.get("analyses") or {}
    weeks = (((an.get("training_volume") or {}).get("results") or {}).get("weeks")) or []
    complete = [w for w in weeks if not w.get("partial")]
    sl = ((an.get("sleep_records") or {}).get("results") or {})
    sleep = sl.get("sleep_avg_min_7d")
    out = dict(base, sleep_mean_h=(float(sleep) / 60.0) if sleep is not None else None)
    if not complete or not any(w.get("has_records") for w in complete):
        return dict(out, status="insufficient")
    last = complete[-4:]
    return dict(out, status="valid", sessions_4wk_mean=float(np.mean([w.get("sessions") or 0 for w in last])))


def self_plan(base: WeekPlan, I: dict | None, tr: PersonTraits, week: int, crn: CRN, p: BehaviourParamsV2) -> WeekPlan:
    """pi_A: own reaction to the Insight (identical in A and B for the same history). Only a 'valid' Insight acts;
    missing / insufficient / error give no reaction (recorded by the caller)."""
    if I is None or I.get("status", "valid") != "valid":
        return base
    plan = WeekPlan(**{**base.__dict__, "sets": dict(base.sets), "load_rel": dict(base.load_rel), "source": {"layer": "self"}})
    s4 = I.get("sessions_4wk_mean")
    if p.pi_A_rule == "discrepancy":
        # R4: the Analytics value (recorded sessions/week) against the person's own planned frequency (control theory of
        # self-regulation): below -> add a day, above -> remove a day (>= 1 kept), equal -> unchanged; probability psi_A
        std = min(7.0, tr.n_plan_mean)
        if s4 is not None and crn.u("selfA", week, "sess") < p.psi_A:
            if s4 < std and len(plan.train_days) < 7:
                free = [d for d in range(7) if d not in plan.train_days]
                plan.train_days = sorted(plan.train_days + [free[int(crn.u("selfA", week, "day") * len(free))]])
            elif s4 > std and len(plan.train_days) > 1:
                plan.train_days = sorted(d for k, d in enumerate(plan.train_days) if k != int(crn.u("selfA", week, "day") * len(plan.train_days)))
    elif p.pi_A_rule == "revision":
        # S1 (docs/fg_reset_001_s1_prereg.md S1-1): the planned frequency itself is revised by `revise_standard` before the
        # week's plan is drawn (the caller passes tr with the current standard); here only the effort response of R5 acts:
        # below the (revised) own plan -> execution shortfall closed in share psi_A. No coasting branch (Theobald: success -> raise).
        std = min(7.0, tr.n_plan_mean)
        if s4 is not None and s4 < std:
            plan.exec_gap_close = p.psi_A
    elif p.pi_A_rule == "exec_gap":
        # R5 (structure S2, prereg R5-2): same comparison with the own planned frequency; below -> the execution shortfall of the
        # planned days is closed in proportion psi_A this week (p_exec -> p_exec + psi_A (1 - p_exec)); above -> one day removed
        # w.p. psi_A (coasting, as R4); equal -> unchanged. The own standard (planned days) is not moved.
        std = min(7.0, tr.n_plan_mean)
        if s4 is not None and s4 < std:
            plan.exec_gap_close = p.psi_A
        elif p.pi_A_coast and s4 is not None and s4 > std and crn.u("selfA", week, "sess") < p.psi_A and len(plan.train_days) > 1:
            plan.train_days = sorted(d for k, d in enumerate(plan.train_days) if k != int(crn.u("selfA", week, "day") * len(plan.train_days)))
    else:
        trig = s4 is not None and (p.pi_A_rule == "any" or s4 < tr.n0 - 0.5)
        if trig and crn.u("selfA", week, "sess") < p.psi_A and len(plan.train_days) < 7:
            free = [d for d in range(7) if d not in plan.train_days]
            plan.train_days = sorted(plan.train_days + [free[int(crn.u("selfA", week, "day") * len(free))]])
    psi_s = p.psi_A if p.psi_A_sleep is None else p.psi_A_sleep
    if I.get("sleep_mean_h") is not None and I["sleep_mean_h"] < 6.5 and crn.u("selfA", week, "sleep") < psi_s:
        plan.sleep_shift_min = 15.0
    return plan


# ------------------------------------------------------------------ Guidance Gd (mock; test-only) -- structured items
def revise_standard(n_prev: float, I: dict | None, crn: CRN, week: int, p: BehaviourParamsV2) -> float:
    """S1-1 plan revision (Theobald et al. 2025 goal revision after success / failure) on the existing planned frequency.

    d = s4 - min(7, n_prev); d >= 0 -> +1 day w.p. theta_up (if n_prev + 1 <= 7); d < 0 -> -1 day w.p. theta_down * min(1, |d|)
    (if n_prev - 1 >= 1); otherwise unchanged. Only a valid Insight acts (Analytics shows the record); same function in A and B."""
    if I is None or I.get("status", "valid") != "valid" or I.get("sessions_4wk_mean") is None:
        return n_prev
    d = float(I["sessions_4wk_mean"]) - min(7.0, n_prev)
    u = crn.u("selfA", week, "rev")
    if d >= 0:
        return n_prev + 1.0 if (n_prev + 1.0 <= 7.0 and u < p.theta_up) else n_prev
    return n_prev - 1.0 if (n_prev - 1.0 >= 1.0 and u < p.theta_down * min(1.0, abs(d))) else n_prev


def revision_probs(n_prev: float, s4: float, p: BehaviourParamsV2) -> tuple[float, float, float]:
    """(P(+1), P(0), P(-1)) of `revise_standard` (for the S1-6 check)."""
    d = s4 - min(7.0, n_prev)
    up = p.theta_up if (d >= 0 and n_prev + 1.0 <= 7.0) else 0.0
    dn = p.theta_down * min(1.0, abs(d)) if (d < 0 and n_prev - 1.0 >= 1.0) else 0.0
    return up, 1.0 - up - dn, dn


def mock_guidance(I: dict, tr: PersonTraits, week: int, crn: CRN, p: BehaviourParamsV2, bw: float) -> list[dict]:
    items = []
    def add(domain, target_var, direction, magnitude, unit, **kw):
        items.append(dict(item_id=f"w{week}-{domain}-{len(items)}", domain=domain, target_var=target_var, direction=direction,
                          magnitude=magnitude, unit=unit, valid_days=7, constraints=kw.get("constraints", {}),
                          appropriate=kw.get("appropriate", True), source="mock_test_only"))
    s = I["sessions_4wk_mean"]
    if s < 2.0:
        add("sessions", "sessions_per_week", "increase", 1, "session")
    elif s > 5.5:
        add("sessions", "sessions_per_week", "decrease", 1, "session", constraints={"rest_day": True})
    for l in tr.lifts_done:
        v = I["fractional_sets_last_week"][l]
        sl = I["e1rm_slope_per_week"][l]
        if v < 4 and (sl is None or sl <= 0.25):
            add("sets", f"sets_{l}", "increase", 2, "sets/session")
        elif v > 15:
            add("sets", f"sets_{l}", "decrease", 2, "sets/session")
        elif sl is not None and sl <= 0:
            add("load", f"load_{l}", "decrease", 0.05, "relative", constraints={"deload_weeks": 1})
    wt = I["weight_trend_kg_per_week"]
    if wt is not None and wt > 0.3:
        add("energy", "energy_rel", "decrease", 0.10, "relative")
    elif wt is not None and wt < -0.5:
        add("energy", "energy_rel", "increase", 0.10, "relative")
    if I["protein_g_per_kg"] is not None and I["protein_g_per_kg"] < 1.2:
        add("energy", "protein_g_per_kg", "increase", 1.6, "g/kg", constraints={"energy_neutral": True})
    if I["sleep_mean_h"] is not None and I["sleep_mean_h"] < 7.0:
        add("sleep", "bedtime", "increase", 30, "min earlier")
    elif I["sleep_mean_h"] is not None and I["sleep_mean_h"] > 9.5:
        add("sleep", "bedtime", "decrease", 30, "min later")
    if I["late_caffeine_events"] > 0:
        add("caffeine", "caffeine_latest_h", "decrease", 14.0, "clock hour")
    if I["caffeine_mg_per_day"] > 400:
        add("caffeine", "caffeine_rel", "decrease", 0.25, "relative")
    if p.inappropriate_share > 0 and crn.u("guid", week, "inappropriate") < p.inappropriate_share:
        k = int(crn.u("guid", week, "inapp_kind") * 3)
        if k == 0:
            add("sessions", "sessions_per_week", "increase", 3, "session", appropriate=False)
        elif k == 1:
            add("energy", "energy_rel", "decrease", 0.35, "relative", appropriate=False)
        else:
            for l in tr.lifts_done:
                add("sets", f"sets_{l}", "increase", 6, "sets/session", appropriate=False)
    return items


# ------------------------------------------------------------------ P_D, P_J, K
D_CATS = ("accept", "later", "modify", "no_response", "reject")


def decision_probs(p: BehaviourParamsV2, n_prior: int) -> np.ndarray:
    base = np.array(p.pD, float)
    f = math.exp(-p.habituation * n_prior)
    adj = base.copy()
    adj[0] *= f
    adj[1] *= f
    adj[3] += (base[0] + base[1]) * (1 - f)            # lost engagement becomes no response
    adj = adj / adj.sum()
    return adj


def decide(item: dict, n_prior: int, crn: CRN, p: BehaviourParamsV2, week: int) -> dict:
    jd = dict(p.J_eff_domain)
    if p.kernel_mode == "effective" and item["domain"] in jd:
        return decide_effective(item, n_prior, crn, p, week, jd[item["domain"]])
    if p.kernel_mode not in ("decomposed", "effective"):
        raise ValueError(p.kernel_mode)
    probs = decision_probs(p, n_prior)
    D = D_CATS[crn.cat(probs, "guidD", week, item["item_id"])]
    executes = False
    if D == "accept" or D == "modify":
        executes = crn.u("guidE", week, item["item_id"]) < p.p_exec_accept
    elif D == "later":
        executes = crn.u("guidE", week, item["item_id"]) < p.p_exec_later
    J = 0.0
    if executes and not p.null_effect:
        a = p.J_mean * p.J_conc
        J = crn.beta(a, p.J_conc - a, "guidJ", week, item["item_id"])
        if D == "modify":
            J *= p.modify_factor
    start_day = 0 if D in ("accept", "modify") else int(crn.u("guidL", week, item["item_id"]) * 7)
    if not 0.0 <= J <= 1.0:
        raise ValueError("J outside [0,1]")
    return dict(item_id=item["item_id"], D=D, executes=executes, J=J, start_weekday=start_day if executes else None, probs=probs.tolist())


def expected_J_decomposed(p: BehaviourParamsV2) -> float:
    """E[J] of the decomposed kernel at n_prior = 0 (used to scale effective kernels for the low/high scenarios)."""
    pd_ = np.array(p.pD, float)
    pe_ = np.array([p.p_exec_accept, p.p_exec_later, p.p_exec_accept, 0.0, 0.0])
    jf = np.array([1.0, 1.0, p.modify_factor, 0.0, 0.0])
    return float((pd_ * pe_ * jf).sum() * p.J_mean)


def scaled_effective(scenario: str, base: dict, cap: float = 0.98) -> dict:
    """Effective-kernel version of a behaviour scenario: J_eff of each identified domain scaled by the decomposed
    E[J](scenario) / E[J](mid) (cap 0.98 so that the Beta mean stays < 1); null keeps null_effect."""
    r = expected_J_decomposed(params_for(scenario)) / expected_J_decomposed(params_for("mid"))
    return dict(base, J_eff_domain=tuple((d, min(cap, j * r)) for d, j in base["J_eff_domain"]))


def decide_effective(item: dict, n_prior: int, crn: CRN, p: BehaviourParamsV2, week: int, J_eff: float) -> dict:
    """FG-P4-005 effective kernel (acceptance and execution not separately identified): execute with probability
    pi = min(1, J_eff / J_mean) * exp(-h n_prior), J ~ Beta(mean m = J_eff / min(1, J_eff / J_mean), conc), so that
    E[J] = J_eff at n_prior = 0. D is recorded as 'accept' (executes) or 'no_response'."""
    pi0 = min(1.0, J_eff / p.J_mean)
    m = J_eff / pi0
    pi = pi0 * math.exp(-p.habituation * n_prior)
    executes = crn.u("guidE", week, item["item_id"]) < pi
    J = 0.0
    if executes and not p.null_effect:
        a = m * p.J_conc
        J = crn.beta(a, p.J_conc - a, "guidJ", week, item["item_id"])
    if not 0.0 <= J <= 1.0:
        raise ValueError("J outside [0,1]")
    return dict(item_id=item["item_id"], D="accept" if executes else "no_response", executes=executes, J=J,
                start_weekday=0 if executes else None, probs=[pi, 0.0, 0.0, 1.0 - pi, 0.0])


def p_exec_week(tr: "PersonTraits", plan: "WeekPlan") -> float:
    """Execution probability of a planned day this week (R5 'exec_gap'; = tr.p_exec otherwise)."""
    return tr.p_exec + plan.exec_gap_close * (1.0 - tr.p_exec)


def _round_random(x: float, u: float) -> int:
    lo = math.floor(x)
    return int(lo + (1 if u < x - lo else 0))


def protein_energy_condition(item: dict) -> str | None:
    """R4: energy condition stated by a protein recommendation (kept with the plan; never replaced by a global setting).
    'isocaloric' = total energy kept (constraints.energy_neutral), 'additive' = protein energy added (constraints.energy),
    None = not stated (the caller's default policy applies)."""
    c = item.get("constraints") or {}
    if c.get("energy_neutral"):
        return "isocaloric"
    if c.get("energy") in ("additive", "isocaloric"):
        return c["energy"]
    return None


def apply_guidance(plan_self: WeekPlan, items: list, decisions: list, tr: PersonTraits, crn: CRN, week: int, bw: float) -> WeekPlan:
    """K: u_plan = (1-J) u_self + J u_target (numeric) with randomised rounding for counts; returns U_plan."""
    plan = WeekPlan(**{**plan_self.__dict__, "sets": dict(plan_self.sets), "load_rel": dict(plan_self.load_rel),
                       "load_abs": dict(plan_self.load_abs),
                       "reps_target": dict(plan_self.reps_target), "rest_s": dict(plan_self.rest_s),
                       "train_days": list(plan_self.train_days), "source": {"layer": "plan", "items": []}})
    for it, dc in zip(items, decisions):
        J = dc["J"]
        if J <= 0:
            continue
        sgn = 1 if it["direction"] == "increase" else -1
        tv = it["target_var"]
        val = it.get("value")                              # absolute target (parser v2); None = relative (mock items)
        if tv == "sessions_per_week":
            n_self = len(plan.train_days)
            n_target = min(7, max(1, int(round(val)) if val is not None else n_self + sgn * it["magnitude"]))
            n_new = _round_random((1 - J) * n_self + J * n_target, crn.u("K", week, it["item_id"]))
            if n_new > n_self:
                free = [d for d in range(7) if d not in plan.train_days]
                for k in range(n_new - n_self):
                    plan.train_days.append(free.pop(int(crn.u("K", week, it["item_id"], "add", k) * len(free))))
            elif n_new < n_self:
                for k in range(n_self - n_new):
                    plan.train_days.pop(int(crn.u("K", week, it["item_id"], "rm", k) * len(plan.train_days)))
            plan.train_days.sort()
        elif tv.startswith("sets_") and ":" not in tv:
            l = tv[5:]
            ex = f"barbell_{'bench_press' if l == 'bench' else 'back_squat' if l == 'squat' else 'deadlift'}"
            if ex in plan.sets:
                s_self = plan.sets[ex]
                s_tgt = max(1, s_self + sgn * it["magnitude"])
                plan.sets[ex] = max(1, _round_random((1 - J) * s_self + J * s_tgt, crn.u("K", week, it["item_id"])))
        elif tv.startswith("load_") and ":" not in tv:
            l = tv[5:]
            plan.load_rel[l] = (1 - J) * 0.0 + J * sgn * it["magnitude"]
        elif tv == "energy_rel":
            plan.energy_rel = (1 - J) * plan.energy_rel + J * (plan.energy_rel + sgn * it["magnitude"])
            plan.energy_item = True
        elif tv == "protein_g_per_kg":
            plan.protein_mix = (J, float(val if val is not None else it["magnitude"]))     # executed protein = (1-J) habitual + J target (g/kg)
            plan.protein_energy = protein_energy_condition(it)
            plan.protein_dir = sgn
        elif tv == "bedtime":
            plan.sleep_shift_min = (1 - J) * plan.sleep_shift_min + J * (plan.sleep_shift_min + sgn * it["magnitude"])
        elif tv == "caffeine_latest_h":
            if J > 0 and crn.u("K", week, it["item_id"]) < J:
                plan.caffeine_latest_h = float(val if val is not None else it["magnitude"])
        elif tv == "caffeine_rel":
            plan.caffeine_rel = (1 - J) * plan.caffeine_rel + J * (plan.caffeine_rel + sgn * it["magnitude"])
        # ---- per-exercise targets (FitGraph Guidance parser, FG-P5-001b); `magnitude` is the absolute change
        elif tv.startswith("sets_ex:"):
            ex = tv.split(":", 1)[1]
            if ex in plan.sets:
                s_self = plan.sets[ex]
                s_tgt = max(1, int(round(val)) if val is not None else s_self + sgn * it["magnitude"])
                plan.sets[ex] = max(1, _round_random((1 - J) * s_self + J * s_tgt, crn.u("K", week, it["item_id"])))
        elif tv.startswith("load_ex:"):
            ex = tv.split(":", 1)[1]
            plan.load_rel[ex] = J * sgn * it["magnitude"]
        elif tv.startswith("load_abs_ex:"):
            ex = tv.split(":", 1)[1]
            plan.load_abs[ex] = (J, float(val))
        elif tv.startswith("reps_ex:"):
            ex = tv.split(":", 1)[1]
            r_self = float(plan.reps_target.get(ex, it.get("reference") or 8))
            r_tgt = float(val) if val is not None else r_self + sgn * it["magnitude"]
            plan.reps_target[ex] = max(1, _round_random((1 - J) * r_self + J * r_tgt, crn.u("K", week, it["item_id"])))
        elif tv.startswith("rest_ex:"):
            ex = tv.split(":", 1)[1]
            r_self = float(plan.rest_s.get(ex, it.get("reference") or 120))
            r_tgt = float(val) if val is not None else r_self + sgn * it["magnitude"]
            plan.rest_s[ex] = int(round((1 - J) * r_self + J * r_tgt))
        elif tv.startswith("add_ex:"):
            ex = tv.split(":", 1)[1]
            if ex not in plan.sets and ex in ALL_EXERCISES:
                n = _round_random(J * (val if val is not None else it["magnitude"]), crn.u("K", week, it["item_id"]))
                if n >= 1:
                    plan.sets[ex] = n
                    spec = (it.get("constraints") or {}).get("spec") or {}
                    # the new exercise is executed as recommended (the person has no own value to mix with)
                    if spec.get("load_kg") is not None:
                        plan.load_abs[ex] = (1.0, float(spec["load_kg"]))
                    if spec.get("reps") is not None:
                        plan.reps_target[ex] = int(round(spec["reps"]))
                    if spec.get("rest_s") is not None:
                        plan.rest_s[ex] = int(spec["rest_s"])
        plan.source["items"].append(dict(item_id=it["item_id"], J=J, start_weekday=dc["start_weekday"]))
    return plan
