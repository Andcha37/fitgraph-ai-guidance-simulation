"""Performance feasibility and e1RM observation (Gate 2, FG-P3-001).

Repetitions-to-failure at a relative load come from Nuzzo et al. (2024), Sports Med 54:303-321,
doi:10.1007/s40279-023-01937-7 (CC BY 4.0). Values transcribed from the right-hand tables of Fig. 2
(main model, all exercises other than bench press and leg press) and Fig. 3 (bench press): point
estimates of the mean and of the between-individual SD of maximal repetitions at 15-95 %1RM.

The FitGraph e1RM evaluation reproduces S03 / app.analytics.metrics.e1rm_epley (FitGraph commit
9341e21, read only): non-warm-up sets with a recorded external load > 0 and 1..10 reps,
e1RM = weight * (1 + reps/30), weekly best set per exercise.

Generation (Nuzzo REPS~%1RM) and evaluation (Epley) are different functions on purpose: performed sets
are never produced by inverting Epley, so latent strength and observed e1RM can disagree (no circular
validation).
"""
from __future__ import annotations

import numpy as np

PCT = np.arange(95, 10, -5) / 100.0  # 0.95 .. 0.15
# Fig. 2 (main model): mean, SD
MAIN_MEAN = np.array([3.28, 4.94, 7.15, 9.75, 12.37, 14.80, 17.11, 19.53, 22.43, 25.99, 30.37, 35.75,
                      42.37, 50.50, 60.48, 72.75, 87.79])
MAIN_SD = np.array([1.66, 1.90, 2.19, 2.51, 2.88, 3.31, 3.80, 4.37, 5.02, 5.76, 6.61, 7.60, 8.72, 10.02,
                    11.50, 13.21, 15.17])
# Fig. 3 (bench press): mean, SD
BENCH_MEAN = np.array([2.59, 4.11, 6.23, 8.82, 11.51, 14.08, 16.59, 19.34, 22.79, 27.25, 33.01, 40.45,
                       50.10, 62.62, 78.88, 100.02, 127.49])
BENCH_SD = np.array([1.25, 1.46, 1.71, 1.99, 2.33, 2.72, 3.17, 3.70, 4.31, 5.03, 5.87, 6.86, 8.00, 9.33,
                     10.89, 12.71, 14.83])

E1RM_MAX_REPS = 10  # FitGraph app.analytics.metrics


def table_for(lift: str):
    """Bench press has its own table; squat and deadlift use the main model (Nuzzo: main table applies to
    all exercises other than bench press and leg press)."""
    return (BENCH_MEAN, BENCH_SD) if lift == "bench" else (MAIN_MEAN, MAIN_SD)


def reps_mean_sd(load_frac: float, lift: str) -> tuple[float, float]:
    """Mean and between-individual SD of maximal reps at relative load `load_frac` (= w/S).

    15-95 %1RM: linear interpolation of log(mean) and of SD on the published 5% grid.
    95-100 %1RM: log-linear to 1 rep at 100% (assumption A-O1; Nuzzo report that their model
    over-predicts near 100%). Above 100%: not liftable (0 reps). Below 15%: outside the table -> error.
    """
    mean, sd = table_for(lift)
    x = PCT[::-1]
    if load_frac > 1.0:
        return 0.0, 0.0
    if load_frac < x[0]:
        raise ValueError("relative load below 15 %1RM is outside the Nuzzo table")
    if load_frac > 0.95:
        w = (load_frac - 0.95) / 0.05
        m = float(np.exp((1 - w) * np.log(mean[0]) + w * np.log(1.0)))
        s = float((1 - w) * sd[0])
        return m, s
    m = float(np.exp(np.interp(load_frac, x, np.log(mean[::-1]))))
    s = float(np.interp(load_frac, x, sd[::-1]))
    return m, s


def max_reps(load_frac: float, lift: str, z_person: float, eps_day: float = 0.0, sd_within: float = 0.0) -> int:
    """R_max = floor(max(0, mean + SD * z_person + sd_within * eps_day)).

    z_person: between-individual standard-normal score (fixed per person and lift, drawn once).
    sd_within: within-person day-to-day SD in reps -- UNIDENTIFIED (scenario value; default 0).
    """
    m, s = reps_mean_sd(load_frac, lift)
    if m == 0.0:
        return 0
    return int(np.floor(max(0.0, m + s * z_person + sd_within * eps_day)))


def performed_reps(r_planned: int, r_max: int, rir_target: int) -> int:
    """R_actual = min(R_planned, max(0, R_max - RIR_target)) -- the brief's execution function (researcher-proposed)."""
    return int(min(r_planned, max(0, r_max - rir_target)))


def e1rm_epley(weight_kg, reps):
    if weight_kg is None or reps < 1 or reps > E1RM_MAX_REPS:
        return None
    return weight_kg * (1 + reps / 30)


def eligible(set_row: dict) -> bool:
    """FitGraph S03 eligibility: not warm-up, external load recorded and > 0, 1..10 reps."""
    if set_row.get("set_type") == "warmup":
        return False
    w = set_row.get("weight_kg")
    if w is None or w <= 0:
        return False
    return 1 <= set_row["reps"] <= E1RM_MAX_REPS


def weekly_best_e1rm(sets: list[dict]) -> float | None:
    vals = [e1rm_epley(s["weight_kg"], s["reps"]) for s in sets if eligible(s)]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None
