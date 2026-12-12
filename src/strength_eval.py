"""Strength evaluation protocol (FG-P4-001 §7). Three outcomes are stored separately and never fill each other:

  latent_S       the model's latent 1RM (simulator truth; never seen by any decision or evaluator)
  standard_e1RM  standardised test at weeks 0, 13, 26, 39, 52 (candidate primary outcome)
  s03_e1RM       weekly best Epley e1RM from everyday FitGraph records (S03 rules), with missingness reasons

Standardised test (protocol candidate, identical in worlds A and B, evaluation-only: it adds no training exposure
T and is not shown to the Guidance layer before the evaluation week has passed):
  1. Reference E_ref from observations only: last standardised e1RM; else the latest S03 e1RM within 28 days;
     else a body-weight ramp start (protocol constant ratio x body weight; not data, not latent).
  2. AMRAP set at load w = round_2.5(0.85 * E_ref) to RIR 0. reps r come from the Nuzzo capacity model.
  3. r > 10 -> w = round_2.5(max(1.10 w, 0.85 w (1 + min(r,30)/30))) (observed reps only); r = 0 -> w = round_2.5(0.90 w);
     at most 4 attempts. (A fixed +10 % step could not reach the 1-10 rep window from a body-weight ramp start.)
  4. standard_e1RM = Epley(w, r) for the first attempt with 1 <= r <= 10; otherwise missing ('test_failed').
The load choice function receives only observations; latent S is passed only to the rep-capacity generator.
"""
from __future__ import annotations

import math

import observation_model as om

TEST_WEEKS = (0, 13, 26, 39, 52)
RAMP_RATIO = {("M", "bench"): 0.6, ("M", "squat"): 0.8, ("M", "deadlift"): 1.0,
              ("F", "bench"): 0.35, ("F", "squat"): 0.5, ("F", "deadlift"): 0.7}   # protocol constants


def round_plate(w: float, step: float = 2.5) -> float:
    """Nearest plate step for a positive load (at least one step). 0 kg (bodyweight) stays 0: FG-P5-002 F6."""
    if w <= 0:
        return 0.0
    return max(step, step * round(w / step))


def reference_load(obs_history: dict, sex: str, bw: float, lift: str, day: int) -> tuple[float, str]:
    """obs_history: {'standard': [(day, e1rm)], 's03': [(day, e1rm)]} -- observations only."""
    std = [v for d, v in obs_history.get("standard", []) if d < day and v is not None]
    if std:
        return std[-1], "last_standard_test"
    s03 = [v for d, v in obs_history.get("s03", []) if day - 28 <= d < day and v is not None]
    if s03:
        return s03[-1], "recent_s03"
    return RAMP_RATIO[(sex, lift)] * bw / 0.85, "bodyweight_ramp"


def standardized_test(latent_S: float, z_person: float, lift: str, obs_history: dict, sex: str, bw: float, day: int,
                      eps_day: float = 0.0, sd_within: float = 0.0, max_attempts: int = 4) -> dict:
    E_ref, src = reference_load(obs_history, sex, bw, lift, day)
    w = round_plate(0.85 * E_ref)
    attempts = []
    for _ in range(max_attempts):
        rel = w / latent_S
        if rel < 0.15:
            r = 99  # below the capacity table: certainly > 10 reps
        else:
            r = om.performed_reps(99, om.max_reps(rel, lift, z_person, eps_day, sd_within), 0)
        attempts.append((w, r))
        if 1 <= r <= om.E1RM_MAX_REPS:
            return dict(standard_e1RM=om.e1rm_epley(w, r), reason=None, ref_source=src, attempts=attempts,
                        eval_only=True)
        if r > om.E1RM_MAX_REPS:
            # observation-based step: aim at 85 % of the Epley reading of this AMRAP (reps capped at 30), >= +10 %
            w = round_plate(max(1.10 * w, 0.85 * w * (1 + min(r, 30) / 30)))
        else:
            w = round_plate(0.90 * w)
    return dict(standard_e1RM=None, reason="test_failed", ref_source=src, attempts=attempts, eval_only=True)


def s03_week(sets: list[dict]) -> dict:
    """S03 weekly best with an explicit reason when missing (never a silent drop)."""
    v = om.weekly_best_e1rm(sets)
    if v is not None:
        return dict(s03_e1RM=v, reason=None)
    if not sets:
        reason = "no_sets"
    elif all(s.get("set_type") == "warmup" for s in sets):
        reason = "warmup_only"
    elif all((s.get("weight_kg") or 0) <= 0 for s in sets if s.get("set_type") != "warmup"):
        reason = "no_external_load"
    elif all(s["reps"] > om.E1RM_MAX_REPS for s in sets if s.get("set_type") != "warmup" and (s.get("weight_kg") or 0) > 0):
        reason = "reps_gt_10"
    else:
        reason = "no_eligible_set"
    return dict(s03_e1RM=None, reason=reason)


def outcome_record(latent_S: float, test: dict | None, s03: dict) -> dict:
    """The three outcomes as separate fields (E2)."""
    return dict(latent_S=float(latent_S),
                standard_e1RM=None if test is None else test["standard_e1RM"],
                standard_reason=None if test is None else test["reason"],
                s03_e1RM=s03["s03_e1RM"], s03_reason=s03["reason"])
