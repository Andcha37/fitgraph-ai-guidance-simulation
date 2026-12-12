"""Coupled physiology-strength system with one right-hand side (FG-P3-002).

State vector (order fixed):
  minimal model (11 states):  X = (F, L, G, ECF, AT, S_b, S_s, S_d, T_b, T_s, T_d)
  extended model (12 states): X = (F, L, G, ECF, AT, M, S_b, S_s, S_d, T_b, T_s, T_d)
In the minimal model M is algebraic, M = r_M * L, and is not a state.

Units (time t in days everywhere):
  F, L, M, R = L - M  kg      G  kg      ECF  L (taken as kg)      AT  kJ/d
  S_j  kg (latent 1RM of bench, squat, deadlift)
  T_j  week (effective training time; increases only while that lift is trained)
Inputs u(day), piecewise constant within [day, day+1):
  EI, CI   kJ/d          dNa  mg/d        delta  kJ/kg/d (habitual activity, PAL_base, no structured exercise)
  E_ex     kJ/d   energy of structured exercise *above* the habitual level counted in delta (no double counting)
  g        (3,)  dimensionless exposure rate, week of effective training per calendar week (0 = not trained)
  d        (3,)  kg/d  strength decay rate (UNIDENTIFIED; default 0)
  H        kg/d  training-driven lean accretion (HOLD; default 0)

Equations (vector operations element-wise, ⊙ = Hadamard product):
  Hall block: physiology_hall.rates with delta_eff = delta + E_ex / BW  (exact: delta enters EE only as delta*BW)
  dT/dt = g / 7                                   [week/day]
  dS/dt = b ⊙ (dT/dt) / (T + c) - d               [kg/day]; b (3,) kg, c (3,) week
  extended: dM/dt = r_M (dL/dt - H) + H,  dR/dt = dL/dt - dM/dt
g appears once: it sets how fast T grows; the log term is integrated in T. Over a day with constant g the
exact solution is S(t+1) = S(t) + b ln((T(t+1) + c)/(T(t) + c)) - d, T(t+1) = T(t) + g/7 (see `strength_day_step`).
No strength term feeds back into the Hall block; S does not depend on F, L, M (no evidence; see dependency matrix).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from physiology_hall import HallParams, Baseline, rates, body_weight, check_domain

DAYS_PER_WEEK = 7.0
LIFTS = ("bench", "squat", "deadlift")


@dataclass
class StrengthParams:
    b: np.ndarray                     # kg, growth scale per lift (per unit ln((T+c)/c))
    c: np.ndarray                     # week, time offset (removes T = 0 singularity)

    def __post_init__(self):
        self.b = np.asarray(self.b, float)
        self.c = np.asarray(self.c, float)
        if self.b.shape != (3,) or self.c.shape != (3,):
            raise ValueError("b and c must have shape (3,)")
        if np.any(self.c <= 0):
            raise ValueError("c must be > 0 (week)")


@dataclass
class CoupledModel:
    base: Baseline
    strength: StrengthParams
    extended: bool = False            # True: M is an independent state (12 states)
    r_M: float = float("nan")         # M0 / L0
    hall: HallParams = field(default_factory=HallParams)

    @property
    def n(self) -> int:
        return 12 if self.extended else 11

    # index helpers
    @property
    def iS(self) -> slice:
        return slice(6, 9) if self.extended else slice(5, 8)

    @property
    def iT(self) -> slice:
        return slice(9, 12) if self.extended else slice(8, 11)

    def x0(self, S0, T0=(0.0, 0.0, 0.0), M0=None) -> np.ndarray:
        b = self.base
        hall = [b.F0, b.L0, b.G0, b.ECF0, 0.0]
        if self.extended:
            if M0 is None:
                M0 = self.r_M * b.L0
            if not 0 < M0 < b.L0:
                raise ValueError("need 0 < M0 < L0")
            hall.append(M0)
        return np.array(hall + list(S0) + list(T0), float)

    def M(self, x) -> float:
        return x[5] if self.extended else self.r_M * x[1]


def _u_hall(u: dict, BW: float, base: Baseline) -> dict:
    delta = u.get("delta", base.delta) + u.get("E_ex", 0.0) / BW
    return dict(EI=u["EI"], CI=u["CI"], dNa=u.get("dNa", 0.0), H=u.get("H", 0.0), delta=delta)


def rhs(t, x, u: dict, m: CoupledModel, full: bool = False):
    """Common right-hand side. Returns dx (and the Hall diagnostics if full=True)."""
    F, L, G, ECF = x[0], x[1], x[2], x[3]
    BW = body_weight(F, L, G, ECF, m.hall)
    r = rates(x[:5], _u_hall(u, BW, m.base), m.base, m.hall)
    dx = np.empty(m.n)
    dx[:5] = r["dx"]
    H = u.get("H", 0.0)
    if m.extended:
        dx[5] = m.r_M * (r["dx"][1] - H) + H
    g = np.asarray(u.get("g", np.zeros(3)), float)
    if np.any(g < 0):
        raise ValueError("exposure rate g must be >= 0")
    d = np.asarray(u.get("d", np.zeros(3)), float)
    T = x[m.iT]
    dT = g / DAYS_PER_WEEK
    dx[m.iT] = dT
    dx[m.iS] = m.strength.b * dT / (T + m.strength.c) - d
    return (dx, r) if full else dx


def strength_day_step(S, T, g, d, sp: StrengthParams):
    """Exact one-day solution of the strength block for constant g, d within the day."""
    Tn = T + np.asarray(g, float) / DAYS_PER_WEEK
    Sn = S + sp.b * np.log((Tn + sp.c) / (T + sp.c)) - np.asarray(d, float)
    return Sn, Tn


def simulate(m: CoupledModel, x_init, inputs, days: int, method="RK45", rtol=1e-9, atol=1e-11):
    """Integrate the common RHS day by day (solver restarted at each input change)."""
    x = np.array(x_init, float)
    X = np.zeros((days + 1, m.n))
    X[0] = x
    diag = dict(EE=np.zeros(days + 1), BW=np.zeros(days + 1), max_energy_residual=0.0)
    _, r0 = rhs(0.0, x, inputs(0), m, full=True)
    diag["EE"][0], diag["BW"][0] = r0["EE"], r0["BW"]
    for day in range(days):
        u = inputs(day)
        sol = solve_ivp(rhs, (day, day + 1), x, method=method, rtol=rtol, atol=atol, args=(u, m))
        if not sol.success:
            raise RuntimeError(f"solver failed on day {day}: {sol.message}")
        x = sol.y[:, -1]
        check_domain(x[:5], day + 1)
        if np.any(x[m.iS] <= 0):
            raise ValueError(f"strength left its domain on day {day + 1}")
        _, r = rhs(day + 1.0, x, u, m, full=True)
        diag["max_energy_residual"] = max(diag["max_energy_residual"], abs(r["energy_residual"]))
        diag["EE"][day + 1], diag["BW"][day + 1] = r["EE"], r["BW"]
        X[day + 1] = x
    return dict(t=np.arange(days + 1), X=X, **diag)


# ---------------------------------------------------------------- Hall equilibrium (H = 0, constant input)
def hall_equilibrium(base: Baseline, EI: float, CI: float, delta: float | None = None, dNa: float = 0.0,
                     p: HallParams = HallParams()) -> dict:
    """Algebraic steady state of the Hall block for constant (EI, CI, dNa, delta) and H = 0.

    G* = sqrt(CI/k_G); ECF* = ECF0 + (dNa - xi_CI (1 - CI/CI_b))/xi_Na; AT* = beta_AT dEI.
    F*, L* lie on the invariant L - L0 = C_kg ln(F/F0) (H = 0) and satisfy EE = EI, where at rest
    EE = K + g_F F + g_L L + delta BW + beta_TEF dEI + AT* (all derivatives zero).
    """
    delta = base.delta if delta is None else delta
    dEI = EI - base.EI_b
    G = np.sqrt(CI / base.k_G)
    ECF = base.ECF0 + (dNa - p.xi_CI * (1.0 - CI / base.CI_b)) / p.xi_Na
    AT = p.beta_AT * dEI

    def L_of(F):
        return base.L0 + p.forbes_C_kg * np.log(F / base.F0)

    def resid(F):
        L = L_of(F)
        BW = body_weight(F, L, G, ECF, p)
        return base.K + p.gamma_F * F + p.gamma_L * L + delta * BW + p.beta_TEF * dEI + AT - EI

    lo, hi = 1e-6, 1e4
    if resid(lo) * resid(hi) > 0:
        raise ValueError("no steady state with F > 0 for this input")
    F = brentq(resid, lo, hi, xtol=1e-13, rtol=1e-15)
    L = L_of(F)
    return dict(F=F, L=L, G=G, ECF=ECF, AT=AT, W=body_weight(F, L, G, ECF, p))


def forbes_invariant_residual(X, base: Baseline, p: HallParams = HallParams()) -> np.ndarray:
    """L - L0 - C_kg ln(F/F0); identically 0 when H = 0 (dL/dF = C_kg / F)."""
    return X[:, 1] - base.L0 - p.forbes_C_kg * np.log(X[:, 0] / base.F0)
