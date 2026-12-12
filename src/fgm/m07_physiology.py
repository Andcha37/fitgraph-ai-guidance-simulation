"""M07 Physiology F (R6-M).

Input:  current 13-state vector (contracts: PhysioState order), M06 input u, the person's model (fg_reset_physio.ModelR with
        Hall baseline and person parameters), day, integration tolerances
Output: next-day state, step diagnostics (EE, energy residual, ...); raises fg_reset_physio.StateError on a constraint failure
Code:   fg_reset_physio.step_day / rhs and physiology_hall (unchanged). This module receives no world label, plan or
        Guidance object.
"""
from __future__ import annotations

import numpy as np

import fg_reset_physio as fp

StateError = fp.StateError


def step(m: fp.ModelR, x: np.ndarray, u: dict, day: int, rtol: float, atol: float) -> tuple[np.ndarray, dict]:
    return fp.step_day(m, x, u, day, rtol=rtol, atol=atol)


def net_energy_increment(m: fp.ModelR, x: np.ndarray, u: dict, day: int, dg: dict) -> float:
    """Trapezoid diagnostic of intake minus expenditure over the day (diagnostic only)."""
    return u["EI"] - 0.5 * (fp.rhs(day, x, u, m, full=True)[1]["EE"] + dg["EE"])
