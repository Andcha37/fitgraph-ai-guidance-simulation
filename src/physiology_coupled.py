"""Gate 2 candidates coupled to the Hall system (FG-P3-001). Status of every piece is in STATUS.

None of these candidates is approved for the main experiment. They exist so that the coupled system
can be tested structurally (energy/mass identities, reductions, singularities) before evidence is in.

  * Torres-type hypertrophy rate H(L): HOLD. Interface only (H enters physiology_hall.rates as an input).
    The Hill-type function below uses case parameters quoted in the task brief (r=0.25, alpha=9, beta=77,
    H1=66 kg, H2=74 kg) that were NOT checked against Torres et al. 2018a/b (no full-text access here);
    its unit (kg/d vs kg/week) is unidentified.
  * SMM transition: minimal structure M(t) = r_M * FFM(t), r_M = M0/FFM0 (mass-consistent, cannot
    represent recomposition). Extended structure dM/dt = f_M(...) is UNIDENTIFIED (interface only).
  * Strength state S = (S_b, S_s, S_d): log-time growth structure after Steele et al. 2023
    (ACCESS_BLOCKED: Table 1 and time coding not verified; machine-exercise coefficients are never used
    for the three barbell lifts). Dose-response g_j and decay d_j: UNIDENTIFIED.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STATUS = {
    "H_coupling_equations": "researcher-derived; energy identity verified numerically (L1 check)",
    "H_value_function": "HOLD (Torres 2018a/b full text not accessed; unit and mapping to training volume unidentified)",
    "smm_minimal": "candidate (mass-consistent; no independent muscle growth)",
    "smm_extended": "UNIDENTIFIED",
    "strength_log_time": "structural candidate; Steele 2023 coefficients ACCESS_BLOCKED",
    "strength_dose_response": "UNIDENTIFIED (Pelland 2026 group RR not convertible to individual rates)",
    "strength_decay": "UNIDENTIFIED",
}


# ---------- hypertrophy rate H (HOLD)
def torres_hill_H(L: float, r=0.25, alpha=9.0, beta=77.0, H1=66.0, H2=74.0) -> float:
    """H(L) = r L^a/(L^a + H1^a) * 1/(1 + (L/H2)^b). Case parameters from the brief; HOLD, not default."""
    a = (L / H1) ** alpha
    return r * a / (1.0 + a) / (1.0 + (L / H2) ** beta)


# ---------- SMM (minimal structure)
@dataclass(frozen=True)
class SMMMinimal:
    r_M: float

    @classmethod
    def from_initial(cls, M0: float, FFM0: float) -> "SMMMinimal":
        if not 0 < M0 <= FFM0:
            raise ValueError("need 0 < M0 <= FFM0")
        return cls(r_M=M0 / FFM0)

    def M(self, W: float, F: float) -> float:
        """M = r_M (W - F). Never adds M back to FFM (no double counting)."""
        return self.r_M * (W - F)


# ---------- strength (structural candidate)
LIFTS = ("bench", "squat", "deadlift")


@dataclass
class StrengthState:
    S: np.ndarray            # latent strength (kg), order LIFTS
    T: np.ndarray            # effective training time (weeks of exposure), per lift


def log_time_step(S: np.ndarray, T: np.ndarray, b: np.ndarray, g: np.ndarray, dT: float = 1.0,
                  d: np.ndarray | None = None, t_offset: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Discrete transition with exposure-weighted time (g enters once, through T):

        T' = T + g*dT,   S' = S + b*ln((T' + c)/(T + c)) - d*dT.

    This is the exact solution over the step of dT_eff/dt = g, dS/dt = b*g/(T_eff + c) - d. g is NOT multiplied
    into the log term again (the FG-P3-001 docstring wrote b*g*ln(...); the code never did; FG-P3-002 fix).
    c = t_offset removes the T=0 singularity of dS/dT = b/T (the first full exposure week gives b*ln((1+c)/c));
    the choice of c is a time-coding assumption that must match the source model (Steele 2023 coding
    not verified). Time advances only by exposure g (g=0: no training -> no growth, only decay d).
    """
    S = np.asarray(S, float)
    T = np.asarray(T, float)
    g = np.clip(np.asarray(g, float), 0.0, None)
    d = np.zeros_like(S) if d is None else np.asarray(d, float)
    Tn = T + g * dT
    gain = b * np.log((Tn + t_offset) / (T + t_offset))
    Sn = S + gain - d * dT
    if np.any(Sn <= 0) or not np.all(np.isfinite(Sn)):
        raise ValueError("strength left its domain (S <= 0 or non-finite)")
    return Sn, Tn
