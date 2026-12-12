"""Hall et al. (2011) adult body-weight model as a coupled ODE system (Gate 1, FG-P3-001).

Source (equations checked against the rendered web appendix, pp. 1-3):
  Hall KD, Sacks G, Chandramohan D, et al. Quantification of the effect of energy imbalance
  on bodyweight. Lancet 2011;378:826-37. doi:10.1016/S0140-6736(11)60812-X.
  Web appendix: https://www.niddk.nih.gov/-/media/Files/BWP/Hall_Lancet_Web_Appendix.pdf

State x = (F, L, G, ECF, AT)   [kg, kg, kg, L, kJ/d]
Inputs u (piecewise constant per day):
  EI      energy intake                       kJ/d
  CI      carbohydrate intake (energy units)  kJ/d      (eq 1 uses CI with rho_G, so CI is energy)
  dNa     change of dietary sodium            mg/d
  delta   physical-activity parameter         kJ/kg/d   (eq 5, 8)
  H       extra lean-tissue rate from resistance training, kg/d (Gate 2 coupling; 0 = Hall model)

Appendix equations implemented (numbers are the appendix's):
  (1) rho_G dG/dt = CI - k_G G^2,  k_G = CI_b / G_init^2
  (2) dECF/dt = (dNa - xi_Na (ECF - ECF_init) - xi_CI (1 - CI/CI_b)) / [Na]
  (3) rho_F dF/dt = (1-p)(EI - EE - rho_G dG/dt),  rho_L dL/dt = p(EI - EE - rho_G dG/dt),  p = C/(C+F)
  (5) EE = K + g_F F + g_L L + delta BW + TEF + AT + eta_L dL/dt + eta_F dF/dt
  (6) TEF = beta_TEF dEI,   (7) tau_AT dAT/dt = beta_AT dEI - AT,   dEI = EI - EI_b
  (8) delta = [(1 - beta_TEF) PAL - 1] RMR / BW
  (9) closed form of EE (substituting (3) into (5))
  Body weight: the appendix defines initial lean mass as BW - F - ECF - G - glycogen water (2.7 g/g),
  so BW = F + L + 3.7 G + ECF (ECF taken as 1 kg/L; an explicit assumption).

Gate 2 coupling (researcher-derived, NOT in Hall or Torres as written; status HOLD for H's value):
  rho_F dF/dt = (1-p) Q - rho_L H,   rho_L dL/dt = p Q + rho_L H,   Q = EI - EE - rho_G dG/dt
  EE = [B + q (EI - rho_G dG/dt) + c_H H] / (1 + q),  q = p eta_L/rho_L + (1-p) eta_F/rho_F,
  c_H = eta_L - eta_F rho_L/rho_F.  With H = 0 this is exactly eq (9).
Energy identity checked at every evaluation: rho_F F' + rho_L L' + rho_G G' = EI - EE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.integrate import solve_ivp

KCAL = 4.184  # kJ per kcal
CARB_KJ_PER_G = 4.0 * KCAL  # Atwater 4 kcal/g; converts carbohydrate grams to CI energy (assumption A-H2)

STATE = ("F", "L", "G", "ECF", "AT")


@dataclass(frozen=True)
class HallParams:
    rho_G: float = 17600.0   # kJ/kg   appendix p1
    rho_F: float = 39500.0   # kJ/kg   appendix p2
    rho_L: float = 7600.0    # kJ/kg   appendix p2
    Na: float = 3220.0       # mg/L    appendix p1 ([Na] = 3.22 mg/ml)
    xi_Na: float = 3000.0    # mg/L/d  appendix p1
    xi_CI: float = 4000.0    # mg/d    appendix p1
    gamma_F: float = 13.0    # kJ/kg/d appendix p2
    gamma_L: float = 92.0    # kJ/kg/d appendix p2
    eta_F: float = 750.0     # kJ/kg   appendix p2
    eta_L: float = 960.0     # kJ/kg   appendix p2
    beta_TEF: float = 0.10   # -       appendix p3
    beta_AT: float = 0.14    # -       appendix p3
    tau_AT: float = 14.0     # d       appendix p3
    forbes_C_kg: float = 10.4  # kg    appendix p2: C = 10.4 kg * rho_L/rho_F
    glycogen_water: float = 2.7  # g water per g glycogen, appendix p1

    @property
    def C(self) -> float:
        return self.forbes_C_kg * self.rho_L / self.rho_F

    @property
    def c_H(self) -> float:
        return self.eta_L - self.eta_F * self.rho_L / self.rho_F


@dataclass
class Baseline:
    """Person-specific constants fixed at t=0 (identical in worlds A and B)."""
    F0: float
    L0: float
    G0: float
    ECF0: float
    EI_b: float   # kJ/d
    CI_b: float   # kJ/d (energy); must be > 0
    delta: float  # kJ/kg/d
    K: float = field(default=float("nan"))
    k_G: float = field(default=float("nan"))

    @property
    def BW0(self) -> float:
        return body_weight(self.F0, self.L0, self.G0, self.ECF0)


def body_weight(F, L, G, ECF, p: HallParams = HallParams()):
    return F + L + (1.0 + p.glycogen_water) * G + ECF


def mifflin_rmr_kcal(sex_male: bool, weight_kg: float, height_cm: float, age: float) -> float:
    """Mifflin-St Jeor resting metabolic rate (kcal/d); used by appendix eq (8)."""
    return 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + (5.0 if sex_male else -161.0)


def delta_from_pal(pal: float, rmr_kj: float, bw: float, p: HallParams = HallParams()) -> float:
    """Appendix eq (8)."""
    return ((1.0 - p.beta_TEF) * pal - 1.0) * rmr_kj / bw


def jackson_fat_kg(sex_male: bool, bw: float, height_m: float, age: float) -> float:
    """Appendix eq (4) (Jackson et al.), used only when initial F is unknown."""
    bmi = bw / height_m ** 2
    if sex_male:
        return bw / 100.0 * (0.14 * age + 37.31 * math.log(bmi) - 103.94)
    return bw / 100.0 * (0.14 * age + 39.96 * math.log(bmi) - 102.01)


def make_baseline(F0, G0, ECF0, BW0, EI_b, CI_b, delta, p: HallParams = HallParams()) -> Baseline:
    """Initial lean mass from the appendix rule L0 = BW0 - F0 - ECF0 - 3.7 G0; K from initial energy balance.

    Energy balance at t=0 (assumption A-H1): with EI = EI_b and CI = CI_b, dG = dF = dL = 0,
    TEF = AT = 0, so EE(0) = EI_b and K = EI_b - g_F F0 - g_L L0 - delta BW0.
    """
    if CI_b <= 0:
        raise ValueError("CI_b must be > 0 (eq 1-2 divide by CI_b / use it to set k_G)")
    if G0 <= 0:
        raise ValueError("G0 must be > 0")
    L0 = BW0 - F0 - ECF0 - (1.0 + p.glycogen_water) * G0
    if L0 <= 0 or F0 <= 0:
        raise ValueError("non-positive initial F or L")
    b = Baseline(F0=F0, L0=L0, G0=G0, ECF0=ECF0, EI_b=EI_b, CI_b=CI_b, delta=delta)
    b.K = EI_b - p.gamma_F * F0 - p.gamma_L * L0 - delta * BW0
    b.k_G = CI_b / G0 ** 2
    return b


def rates(x, u: dict, b: Baseline, p: HallParams = HallParams()) -> dict:
    """All derived quantities and time derivatives at state x under input u (no side effects)."""
    F, L, G, ECF, AT = x
    EI, CI = u["EI"], u["CI"]
    dNa = u.get("dNa", 0.0)
    H = u.get("H", 0.0)
    delta = u.get("delta", b.delta)
    dEI = EI - b.EI_b
    Gdot = (CI - b.k_G * G * G) / p.rho_G
    ECFdot = (dNa - p.xi_Na * (ECF - b.ECF0) - p.xi_CI * (1.0 - CI / b.CI_b)) / p.Na
    pF = p.C / (p.C + F)
    q = pF * p.eta_L / p.rho_L + (1.0 - pF) * p.eta_F / p.rho_F
    BW = body_weight(F, L, G, ECF, p)
    TEF = p.beta_TEF * dEI
    B = b.K + p.gamma_F * F + p.gamma_L * L + delta * BW + TEF + AT
    EE = (B + q * (EI - p.rho_G * Gdot) + p.c_H * H) / (1.0 + q)
    Q = EI - EE - p.rho_G * Gdot
    xi = u.get("xi_p", 0.0)
    if xi != 0.0 and Q < 0.0:
        # FG-P3-006 E4b: energy partition during a deficit, p* = logistic(logit p + xi); EE and Q recomputed with p*
        lp = math.log(pF / (1.0 - pF)) + xi
        pF = 1.0 / (1.0 + math.exp(-lp))
        q = pF * p.eta_L / p.rho_L + (1.0 - pF) * p.eta_F / p.rho_F
        EE = (B + q * (EI - p.rho_G * Gdot) + p.c_H * H) / (1.0 + q)
        Q = EI - EE - p.rho_G * Gdot
    Fdot = (1.0 - pF) * Q / p.rho_F - p.rho_L / p.rho_F * H
    Ldot = pF * Q / p.rho_L + H
    ATdot = (p.beta_AT * dEI - AT) / p.tau_AT
    # eq (5) evaluated with the derivatives just obtained -> must equal EE (circularity resolved)
    EE_eq5 = B + p.eta_L * Ldot + p.eta_F * Fdot
    energy_residual = p.rho_F * Fdot + p.rho_L * Ldot + p.rho_G * Gdot - (EI - EE)
    return dict(dx=np.array([Fdot, Ldot, Gdot, ECFdot, ATdot]), EE=EE, EE_eq5=EE_eq5, TEF=TEF, B=B,
                p=pF, q=q, BW=BW, Q=Q, energy_residual=energy_residual, eq5_residual=EE - EE_eq5)


def x0(b: Baseline) -> np.ndarray:
    return np.array([b.F0, b.L0, b.G0, b.ECF0, 0.0])


class DomainError(RuntimeError):
    """Raised (never clipped) when a state leaves its physiological domain."""


def check_domain(x, t):
    F, L, G, ECF, AT = x
    if not np.all(np.isfinite(x)):
        raise DomainError(f"non-finite state at t={t}: {x}")
    if F <= 0 or L <= 0 or G <= 0 or ECF <= 0:
        raise DomainError(f"state left domain at t={t}: F={F}, L={L}, G={G}, ECF={ECF}")


def simulate(b: Baseline, inputs, days: int, p: HallParams = HallParams(), method="RK45",
             rtol=1e-8, atol=1e-10, x_init=None, dense_days=False):
    """Integrate day by day; `inputs(day) -> dict` is constant within [day, day+1).

    Restarting the solver at each day boundary keeps input discontinuities out of the step-size control.
    Returns arrays sampled at integer days 0..days and the worst balance residuals seen.
    """
    x = x0(b) if x_init is None else np.array(x_init, float)
    out = np.zeros((days + 1, 5))
    bw = np.zeros(days + 1)
    ee = np.zeros(days + 1)
    out[0] = x
    r0 = rates(x, inputs(0), b, p)
    bw[0], ee[0] = r0["BW"], r0["EE"]
    max_eres = abs(r0["energy_residual"])
    max_eq5 = abs(r0["eq5_residual"])
    nfev = 0
    net = 0.0  # cumulative integral of (EI - EE), kJ: integral energy-balance check

    def aug(t, y, u):
        r = rates(y[:5], u, b, p)
        return np.append(r["dx"], u["EI"] - r["EE"])

    for d in range(days):
        u = inputs(d)
        sol = solve_ivp(aug, (d, d + 1), np.append(x, net), method=method, rtol=rtol, atol=atol, args=(u,))
        if not sol.success:
            raise RuntimeError(f"solver failed on day {d}: {sol.message}")
        nfev += sol.nfev
        x = sol.y[:5, -1]
        net = sol.y[5, -1]
        check_domain(x, d + 1)
        ru = rates(x, u, b, p)  # residuals under the input that was active
        max_eres = max(max_eres, abs(ru["energy_residual"]))
        max_eq5 = max(max_eq5, abs(ru["eq5_residual"]))
        out[d + 1] = x
        bw[d + 1] = ru["BW"]
        ee[d + 1] = ru["EE"]
    closure = stored_energy(out[-1], p) - stored_energy(out[0], p) - net
    return dict(t=np.arange(days + 1), x=out, BW=bw, EE=ee, max_energy_residual=max_eres,
                max_eq5_residual=max_eq5, nfev=nfev, net_energy_kj=net, integral_energy_closure_kj=closure)


def stored_energy(x, p: HallParams = HallParams()) -> float:
    F, L, G, _, _ = x
    return p.rho_F * F + p.rho_L * L + p.rho_G * G


def params_dict(p: HallParams = HallParams()) -> dict:
    d = asdict(p)
    d["C_derived"] = p.C
    d["c_H_derived"] = p.c_H
    return d
