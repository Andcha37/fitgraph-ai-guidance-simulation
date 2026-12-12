"""Physiological validity guard, separate from the mathematical domain (FG-P3-002 §3).

The mathematical domain (F, L, G, ECF > 0, finite) is enforced by physiology_hall.check_domain, which raises.
The validity range is narrower and is only *reported*: the guard never changes a state, never clips, and never
drops a person. It returns, per person, the first day each rule was broken, the rule (cause) and the value.

All thresholds are CANDIDATES (L3) awaiting the researcher's decision (FG-P3-001 decision 2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class GuardRules:
    fat_frac_min_male: float = 0.03      # essential-fat order of magnitude, L3
    fat_frac_min_female: float = 0.10    # L3
    bmi_min: float = 16.0                # L3
    bmi_max: float = 50.0                # L3
    weekly_loss_frac_max: float = 0.015  # fraction of body weight per 7 days, L3
    ecf_rel_change_max: float = 0.10     # |ECF/ECF0 - 1|, L3


def check_trajectory(F, W, ECF, sex_male: bool, height_m: float, rules: GuardRules = GuardRules()) -> dict:
    """Arrays indexed by day. Returns {'valid': bool, 'first_exit_day', 'cause', 'value', 'all': {...}}."""
    F, W, ECF = (np.asarray(a, float) for a in (F, W, ECF))
    events = {}
    ff = F / W
    fmin = rules.fat_frac_min_male if sex_male else rules.fat_frac_min_female
    bmi = W / height_m ** 2
    tests = {
        "fat_fraction_low": (ff < fmin, ff),
        "bmi_low": (bmi < rules.bmi_min, bmi),
        "bmi_high": (bmi > rules.bmi_max, bmi),
        "ecf_change": (np.abs(ECF / ECF[0] - 1.0) > rules.ecf_rel_change_max, ECF / ECF[0] - 1.0),
    }
    if len(W) > 7:
        loss = np.full(len(W), np.nan)
        loss[7:] = (W[:-7] - W[7:]) / W[:-7]
        tests["weekly_loss_fast"] = (np.nan_to_num(loss) > rules.weekly_loss_frac_max, loss)
    for name, (mask, val) in tests.items():
        if mask.any():
            i = int(np.argmax(mask))
            events[name] = dict(day=i, value=float(val[i]))
    if not events:
        return dict(valid=True, first_exit_day=None, cause=None, value=None, all={})
    cause = min(events, key=lambda k: (events[k]["day"], k))
    return dict(valid=False, first_exit_day=events[cause]["day"], cause=cause, value=events[cause]["value"],
                all=events)


def world_summary(results: list[dict]) -> dict:
    """Exit rate and cause counts for one world. Persons are never removed from the denominator."""
    n = len(results)
    exits = [r for r in results if not r["valid"]]
    causes = {}
    for r in exits:
        causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    days = [r["first_exit_day"] for r in exits]
    return dict(n=n, n_exit=len(exits), exit_rate=len(exits) / n if n else float("nan"), causes=causes,
                first_exit_day_median=float(np.median(days)) if days else None, rules=asdict(GuardRules()))


# ---------------------------------------------------------------- FG-P5-002 (F8): warnings vs failures
def check_trajectory_v2(F, L, W, ECF, sex_male: bool, height_m: float, rules: GuardRules = GuardRules()) -> dict:
    """Applicability WARNINGS only (domain/mass/energy failures are StateError / energy-residual checks elsewhere).

    The legacy rule on total W (which contains glycogen water 3.7 G and ECF) is kept and reported as `legacy_W`;
    the weekly-loss rule is re-stated on tissue mass T = F + L as a 7-day rolling mean, compared one week apart:
        loss_t = (mean_{t-13..t-7} T - mean_{t-6..t} T) / mean_{t-13..t-7} W
    so day-to-day water shifts from intake noise do not count. Neither rule removes a person from any denominator."""
    F, L, W, ECF = (np.asarray(a, float) for a in (F, L, W, ECF))
    legacy = check_trajectory(F, W, ECF, sex_male, height_m, rules)
    warn = {}
    T = F + L
    if len(T) >= 14:
        k = np.ones(7) / 7.0
        mT, mW = np.convolve(T, k, "valid"), np.convolve(W, k, "valid")
        loss = (mT[:-7] - mT[7:]) / mW[:-7]
        m = loss > rules.weekly_loss_frac_max
        if m.any():
            i = int(np.argmax(m))
            warn["tissue_weekly_loss_fast"] = dict(day=i + 13, value=float(loss[i]))
    for name in ("fat_fraction_low", "bmi_low", "bmi_high"):
        if name in legacy["all"]:
            warn[name] = legacy["all"][name]
    # ECF: the Hall ECF equation responds to each day's carbohydrate (xi_CI) and sodium; with the published day-to-day
    # intake variance this gives single-day ECF excursions that are water, not a change of state. The applicability
    # rule is therefore stated on the 7-day rolling mean (same smoothing as the tissue rule); the daily rule is kept
    # as information (`info_ecf_daily`) and is not counted as a warning. Decided after the FG-P5-002 smoke run, reported.
    info = {}
    if "ecf_change" in legacy["all"]:
        info["ecf_change_daily"] = legacy["all"]["ecf_change"]
    if len(ECF) >= 7:
        mE = np.convolve(ECF, np.ones(7) / 7.0, "valid")
        rel = mE / mE[0] - 1.0
        m = np.abs(rel) > rules.ecf_rel_change_max
        if m.any():
            i = int(np.argmax(m))
            warn["ecf_change_7d"] = dict(day=i + 6, value=float(rel[i]))
    first = min(warn, key=lambda k: (warn[k]["day"], k)) if warn else None
    return dict(warning=bool(warn), first_warning=first, first_warning_day=warn[first]["day"] if first else None, all=warn, info=info,
                legacy_W=dict(valid=legacy["valid"], first_exit_day=legacy["first_exit_day"], cause=legacy["cause"]))
