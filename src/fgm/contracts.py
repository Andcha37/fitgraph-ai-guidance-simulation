"""R6-M support layer: interface contracts, units and shared constants (docs/fg_reset_001_r6_interface_contract.md).

Existing objects are reused, not redefined:
  PopulationSample  pandas row dict of the existing generator (generate_population_v2 / pilot_engine.demo_population)
  PersonSetup       dict returned by M01 setup_person (keys in PERSON_SETUP_KEYS)
  CommonParams      fg_reset_physio.Symbols (physiology) + fg_reset_engine.BehaviourR (pi0 / piA / Guidance kernel)
  WeeklyPlan        behaviour_v2.WeekPlan
  AnalyticsEvidence (I_mock: behaviour_v2.mock_analytics dict or None, I: behaviour_v2.insight_* dict)
  GuidanceItem      dict (item_id, domain, target_var, direction, magnitude, unit, value, valid_days, ...)
  GuidanceDecision  dict (item_id, D, J, plan_changed, start_weekday[, effect_withheld])
  ActualDayEvents   DayEvents below (new internal carrier of values that were local variables of simulate_world)
  RollingExposure   fgm.m06_physio_input.RollingExposure
  PhysioInput       dict u: EI, CI, E_ex (kJ/day), g (3, bench/squat/deadlift), gM, fP (dimensionless), delta (base activity)
  PhysioState       numpy array (13,) in fg_reset_physio order: F, L, G, ECF, AT, M, S_b, S_s, S_d, T_b, T_s, T_d, T_M
  ObservationBatch  rows recorded into behaviour_v2.ObservedStore (FitGraph tables)
  StepDiagnostics   dict from fg_reset_physio.step_day (EE, energy_residual, ...)
  RunManifest       the dict returned by M09 simulate_world (provenance, gate, status, outputs)
"""
from __future__ import annotations

from dataclasses import dataclass, field

DAYS = 364                      # 52 weeks
SESSION_H = 18.0                # session clock hour
SCHEMA = "fg_reset_001.r5"      # run schema label (unchanged)
R2_LABEL = "literature_synthesis_model_R2 (estimated / transferred / calibrated parameters; not FitGraph user evidence)"

PERSON_SETUP_KEYS = ("model", "traits", "S0", "M0", "BW0", "x0", "delta_base", "bp", "form", "gap", "ref", "pid", "E_u", "E_u_rec",
                     "E_ex_ref")

UNITS = {
    "EI": "kJ/day", "CI": "kJ/day (carbohydrate energy)", "E_ex": "kJ/day (session energy on the day)",
    "g": "dimensionless (bench, squat, deadlift)", "gM": "dimensionless", "fP": "dimensionless",
    "delta": "kJ/kg/day (Hall base activity coefficient)", "EI_kcal": "kcal/day (recorded; includes the recorded gap)",
    "E_macro_kcal": "kcal/day (4C + 4P + 9F)", "P_g": "g/day", "C_g": "g/day", "F_g": "g/day",
    "weight_kg": "kg", "sleep": "h", "caffeine_mg": "mg",
}


@dataclass
class DayEvents:
    """M05 output for one day: the actual behaviour, in the order the existing code recorded it."""
    rows: list = field(default_factory=list)            # (table, row, key) in recording order (caffeine, meals, session + sets, sleep)
    EI_kcal: float = 0.0                                # recorded energy of the day (kcal)
    Em: float = 0.0                                     # macro energy 4C + 4P + 9F (kcal)
    prot: float = 0.0                                   # protein energy (kcal)
    carb: float = 0.0                                   # carbohydrate energy (kcal)
    fat: float = 0.0                                    # fat energy (kcal)
    nut_rule: str | None = None
    gap_errs: list = field(default_factory=list)        # per-meal |recorded gap - expected gap| (kcal)
    session: bool = False
    set_rows: list = field(default_factory=list)        # executed set rows of the session (FitGraph WorkoutSet fields)
    sess_sets: dict = field(default_factory=dict)       # planned sets of the performed exercises
    minutes: float = 0.0                                # session duration (min); 0 without a session
    q: list | None = None                               # observation-layer log effect of sleep + caffeine (session days)
    A: list | None = None                               # acute available strength (kg) on session days
    sleep_h: float = 0.0
    load_trace: list = field(default_factory=list)      # R6-C: (exercise, first working-set load, reason) per performed exercise


@dataclass
class ExecState:
    """M05 carry-over between days (exogenous sleep AR term and the previous night's sleep)."""
    a_slp: float
    last_sleep_h: float
