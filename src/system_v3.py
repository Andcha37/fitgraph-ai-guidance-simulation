"""FG-P3-004: coupled physiology-strength-SMM system v3 (one state vector, one right-hand side).

State (13, order fixed, t in days):
    X = (F, L, G, ECF, AT, M, S_b, S_s, S_d, T_b, T_s, T_d, T_M)
    F, L, M kg; G kg; ECF L; AT kJ/d; S_j kg (latent 1RM); T_j, T_M week (effective exposure time).
    R = L - M (non-SMM lean) is derived; W = F + L + 3.7 G + ECF.

Equations (element-wise; ⊙ Hadamard):
    Hall block      physiology_hall.rates with delta_eff = delta + E_ex/BW and H(t) below (H's energy is charged
                    to fat: rho_F F' = (1-p)Q - rho_L H, the energy-balanced form; cf. Torres 2018 correction)
    T'   = g / 7                                         [week/day], g_j = dose_strength(V_j) (Pelland form)
    S'   = S ⊙ beta ⊙ T' / (T + c) - d                   [kg/day]  (log-scale OPL model; exact, no S0·beta linearisation)
    T_M' = g_M / 7                                       [week/day], g_M = dose_smm(V_M)
    H    = g_M · k_M · exp(-T_M / tau_M)                 [kg/day]  (saturating accretion candidate, L3)
    M'   = r_M (L' - H) + H
With d = 0 and constant beta the strength block has the exact solution S = S0 ((T + c)/(T0 + c))^beta.
g enters only through T (no second multiplication). Units: T, c, tau_M in weeks; t in days; k_M kg/day.

Scale guard: the OPL re-estimate is ln(kg) ~ ln((T+c)/c) (multiplicative). Latella's own model is kg ~ log(time)
(additive, S' = b T'/(T+c)). The two are separate classes with a `scale` tag and are never mixed.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.integrate import solve_ivp

from physiology_hall import HallParams, Baseline, rates, body_weight, check_domain

DPW = 7.0
LIFTS = ("bench", "squat", "deadlift")
N_STATE = 13
I_F, I_L, I_G, I_ECF, I_AT, I_M = 0, 1, 2, 3, 4, 5
I_S = slice(6, 9)
I_T = slice(9, 12)
I_TM = 12


# ------------------------------------------------------------------ dose (Pelland 2026, OSF 6z3xu tables)
# Strength: lnRR(V) = A_s * V/(V+1)   (best-fit 'reciprocal' model: yi ~ (V+1)^-1 + ...; control-adjusted)
# Hypertrophy: lnRR(V) = A_h * (sqrt(V+1) - 1)  (best-fit 'square root' model: yi ~ sqrt(V+1) + ...)
# V = 'fractional' weekly sets (direct sets + 0.5 x indirect sets) for the assessed lift / measured muscle.
# Amplitudes are at the mean intervention duration (~10.7 weeks) and mean frequency; they are NOT used as growth
# rates here: only the SHAPE enters g (normalised so g(0) = 0, g(V_ref) = 1); growth size comes from beta / k_M.
PELLAND_SHAPE = dict(strength="V/(V+1)", hypertrophy="sqrt(V+1)-1", V_unit="fractional weekly sets",
                     source="Pelland et al. 2026 Sports Med doi:10.1007/s40279-025-02344-w; OSF 6z3xu tables")


def f_strength(V):
    V = np.asarray(V, float)
    return V / (V + 1.0)


def f_hyp(V):
    V = np.asarray(V, float)
    return np.sqrt(V + 1.0) - 1.0


def dose_strength(V, V_ref: float):
    """g_j = f(V)/f(V_ref); g(0) = 0, g(V_ref) = 1. V_ref (the competitors' unobserved usual dose) is L3."""
    if V_ref <= 0:
        raise ValueError("V_ref > 0")
    if np.any(np.asarray(V) < 0):
        raise ValueError("V >= 0")
    return f_strength(V) / f_strength(V_ref)


def dose_smm(V, V_ref: float):
    if V_ref <= 0:
        raise ValueError("V_ref > 0")
    if np.any(np.asarray(V) < 0):
        raise ValueError("V >= 0")
    return f_hyp(V) / f_hyp(V_ref)


# ------------------------------------------------------------------ SMM accretion candidate (L3)
def k_M_from_target(tau_M: float, target_kg: float = 1.11, D_week: float = 10.5) -> float:
    """k_M (kg/day) so that 7 k_M tau_M (1 - exp(-D/tau_M)) = target (Benito 2020 Table 2 pooled, 10.5 weeks)."""
    return target_kg / (DPW * tau_M * (1.0 - math.exp(-D_week / tau_M)))


def delta_M_H(D_week, tau_M: float, k_M: float):
    """Accumulated accretion after D weeks at g_M = 1."""
    return DPW * k_M * tau_M * (1.0 - np.exp(-np.asarray(D_week, float) / tau_M))


@dataclass
class SMMParams:
    tau_M: float                       # week, L3 scenario (8 / 26 / 52)
    k_M: float = float("nan")          # kg/day; default: calibrated to 1.11 kg at 10.5 weeks
    target_kg: float = 1.11
    target_week: float = 10.5
    V_ref_M: float = 10.0              # fractional sets/week/muscle group giving g_M = 1 (L3; Pelland median 10.5)

    def __post_init__(self):
        if self.tau_M <= 0:
            raise ValueError("tau_M > 0")
        if not np.isfinite(self.k_M):
            self.k_M = k_M_from_target(self.tau_M, self.target_kg, self.target_week)


# ------------------------------------------------------------------ strength parameter sets (scale-tagged)
@dataclass
class StrengthLog:
    """OPL log-scale model: per-person exponent beta (dimensionless) and offset c (week)."""
    beta: np.ndarray
    c: np.ndarray
    V_ref: float = 6.0                 # L3: fractional weekly sets per lift giving g = 1 (Pelland strength median 6)
    scale: str = "log"
    a: float = 0.0                     # FG-P3-006 E8: elasticity of S to whole-body SMM (0 = prior structure)
    b_N: np.ndarray | None = None      # E8: exponent of the exposure term (= beta: the reference M path is subtracted)
    M_ref_T: np.ndarray | None = None  # E8: exposure grid T_M (weeks) of the person's reference M trajectory
    M_ref: np.ndarray | None = None    # E8: M (kg) along the reference trajectory (g = g_M = 1, habitual energy)

    def __post_init__(self):
        self.beta = np.asarray(self.beta, float)
        self.c = np.asarray(self.c, float)
        if self.b_N is not None:
            self.b_N = np.asarray(self.b_N, float)
        if self.a != 0.0 and (self.b_N is None or self.M_ref is None):
            raise ValueError("E8: a != 0 needs b_N and the reference M path (otherwise beta and a double count)")
        if self.M_ref is not None:
            self.M_ref_T = np.asarray(self.M_ref_T, float)
            self.M_ref = np.asarray(self.M_ref, float)
            self._dMref = np.gradient(self.M_ref, self.M_ref_T)
        if self.scale != "log":
            raise ValueError("StrengthLog must have scale 'log'")
        if self.beta.shape != (3,) or self.c.shape != (3,) or np.any(self.c <= 0):
            raise ValueError("beta, c shape (3,), c > 0")


@dataclass
class StrengthKg:
    """Latella kg-scale additive model (comparison only): S' = b T'/(T+c) - d, b in kg."""
    b: np.ndarray
    c: np.ndarray
    V_ref: float = 6.0
    scale: str = "kg"

    def __post_init__(self):
        self.b = np.asarray(self.b, float)
        self.c = np.asarray(self.c, float)
        if self.scale != "kg":
            raise ValueError("StrengthKg must have scale 'kg'")


def exact_log_strength(S0, T0, T, beta, c):
    """Exact solution for d = 0, constant beta: S = S0 ((T+c)/(T0+c))^beta."""
    return np.asarray(S0, float) * ((np.asarray(T, float) + c) / (np.asarray(T0, float) + c)) ** beta


def linearised_strength(S0, T0, T, beta, c):
    """The FG-P3-002 comparison: additive with b = S0 beta (local linearisation)."""
    return np.asarray(S0, float) + np.asarray(S0, float) * beta * np.log((np.asarray(T, float) + c) / (np.asarray(T0, float) + c))


def strength_day_step_log(S, T, g, beta, c, d=0.0):
    """One day, constant g. d = 0: exact. d > 0: integrated numerically (no closed form is used)."""
    S = np.asarray(S, float)
    T = np.asarray(T, float)
    g = np.asarray(g, float)
    Tn = T + g / DPW
    if np.all(np.asarray(d) == 0):
        return S * ((Tn + c) / (T + c)) ** beta, Tn
    d = np.broadcast_to(np.asarray(d, float), (3,))

    def f(t, y):
        TT = T + g * t / DPW
        return y * beta * (g / DPW) / (TT + c) - d
    sol = solve_ivp(f, (0, 1), S, rtol=1e-11, atol=1e-12)
    return sol.y[:, -1], Tn


# ------------------------------------------------------------------ person mapping from the local OPL fits
SEX_KEY = {1: "M", 2: "F"}


def opl_person_beta(fit: dict, sex: int, lift: str, age: float, bw: float, S0: float, mode: str,
                    z_rank: float | None, eps: float) -> dict:
    """beta_i for one person and lift from the OPL log model.

    ln S = b0 + bA A + bW W + bAW A W + u0 + e;   beta = b1 + b1A A + b1W W + b1AW A W + u1
    A = (age - mean)/2SD, W = (bw - mean)/2SD (W fixed at the initial value: explicit transfer assumption).
    mode:
      'fixed'      u1 = 0 (fixed effects only)
      'raw_cond'   r = ln S0 - fixed intercept part; u1 | r ~ N(c01 r/(v0+s2), v1 - c01^2/(v0+s2))  (extrapolates
                   when the generated population is weaker than competitors)
      'rank_cond'  u0 = sqrt(v0) * z_rank (z_rank = normal score of the person's residual rank in the generated
                   population); u1 | u0 ~ N(c01/v0 u0, v1 - c01^2/v0)  (keeps the covariance; no extrapolation)
    eps: standard normal draw for u1 (fixed per person, common to A and B).
    The intercept is never redrawn: S0 stays the generator's value.
    """
    fx = fit["fixed"]
    sc = fit["scaling"]
    A = (age - sc["age_mean"]) / sc["age_2sd"]
    W = (bw - sc["bw_mean"]) / sc["bw_2sd"]
    lin0 = fx["Intercept"] + fx["A"] * A + fx["W"] * W + fx["A:W"] * A * W
    b_fix = fx["ltm"] + fx["ltm:A"] * A + fx["ltm:W"] * W + fx["ltm:A:W"] * A * W
    C = np.asarray(fit["cov_re"], float)
    v0, c01, v1 = C[0, 0], C[0, 1], C[1, 1]
    s2 = fit["resid_var"]
    r = math.log(S0) - lin0
    if mode == "fixed":
        m, v = 0.0, 0.0
    elif mode == "raw_cond":
        m, v = c01 * r / (v0 + s2), v1 - c01 ** 2 / (v0 + s2)
    elif mode == "rank_cond":
        if z_rank is None:
            raise ValueError("rank_cond needs z_rank")
        u0 = math.sqrt(v0) * z_rank
        m, v = c01 / v0 * u0, v1 - c01 ** 2 / v0
    else:
        raise ValueError(mode)
    u1 = m + math.sqrt(max(v, 0.0)) * eps
    return dict(beta=b_fix + u1, beta_fixed=b_fix, resid_logS0=r, resid_z_opl=r / math.sqrt(v0 + s2), u1=u1, A=A, W=W)


# ------------------------------------------------------------------ model
@dataclass
class ModelV3:
    base: Baseline
    strength: "StrengthLog | StrengthKg"
    smm: SMMParams | None              # None -> H = 0 (minimal comparison model)
    r_M: float                         # M0 / L0 at t = 0
    hall: HallParams = field(default_factory=HallParams)

    def x0(self, S0, M0) -> np.ndarray:
        b = self.base
        if not np.isfinite(M0) or M0 <= 0:
            raise ValueError("M0 must be finite and > 0")
        return np.array([b.F0, b.L0, b.G0, b.ECF0, 0.0, M0, *S0, 0.0, 0.0, 0.0, 0.0], float)

    def H_of(self, TM: float, gM: float) -> float:
        if self.smm is None or gM == 0:
            return 0.0
        return gM * self.smm.k_M * math.exp(-TM / self.smm.tau_M)


def _u_hall(u: dict, BW: float, base: Baseline, H: float) -> dict:
    d = dict(EI=u["EI"], CI=u["CI"], dNa=u.get("dNa", 0.0), H=H,
             delta=u.get("delta", base.delta) + u.get("E_ex", 0.0) / BW)
    if u.get("xi_p", 0.0) != 0.0:
        d["xi_p"] = u["xi_p"]                                  # FG-P3-006 E4b
    return d


def rhs(t, x, u: dict, m: ModelV3, full: bool = False):
    BW = body_weight(x[I_F], x[I_L], x[I_G], x[I_ECF], m.hall)
    g = np.asarray(u.get("g", np.zeros(3)), float)
    gM = float(u.get("gM", 0.0))
    if np.any(g < 0) or gM < 0:
        raise ValueError("exposure rates must be >= 0")
    H = m.H_of(x[I_TM], gM)
    fH = u.get("fH", 1.0)              # FG-P3-006: f_P (E6) x f_rec (E3); 1 = prior
    if fH != 1.0:
        H = H * fH
    r = rates(x[:5], _u_hall(u, BW, m.base, H), m.base, m.hall)
    dx = np.empty(N_STATE)
    dx[:5] = r["dx"]
    dx[I_M] = m.r_M * (r["dx"][1] - H) + H
    T = x[I_T]
    dT = g / DPW
    dx[I_T] = dT
    if "lam" in u:
        # FG-P3-006: decay inside the RHS, d_j = lam_j S_j(t) with a soft floor at S_floor (rate x clip((S-S0)/(1e-4 S0), 0, 1));
        # the state is never clipped
        lam = np.asarray(u["lam"], float)
        S, Sf = x[I_S], np.asarray(u["S_floor"], float)
        d = lam * S * np.clip((S - Sf) / (1e-4 * Sf), 0.0, 1.0)
    else:
        d = np.asarray(u.get("d", np.zeros(3)), float)
    if m.strength.scale == "log" and m.strength.a != 0.0:
        # FG-P3-006 E8: S' = S [b_N T'/(T+c) + a (M'/M - M_ref'(T_M) T_M'/M_ref(T_M))] - d
        # (the morphological share of the reference growth is already inside beta: only M's deviation from the M expected at
        #  the same accumulated exposure acts; with M = M_ref(T_M) the OPL trajectory is reproduced exactly)
        st = m.strength
        Mr = np.interp(x[I_TM], st.M_ref_T, st.M_ref)
        dMr = np.interp(x[I_TM], st.M_ref_T, st._dMref)
        dev = dx[I_M] / x[I_M] - dMr * (gM / DPW) / Mr
        dx[I_S] = x[I_S] * (st.b_N * dT / (T + st.c) + st.a * dev) - d
    elif m.strength.scale == "log":
        dx[I_S] = x[I_S] * m.strength.beta * dT / (T + m.strength.c) - d
    elif m.strength.scale == "kg":
        dx[I_S] = m.strength.b * dT / (T + m.strength.c) - d
    else:
        raise ValueError("unknown strength scale")
    dx[I_TM] = gM / DPW
    if full:
        r = dict(r, H=H, BW=BW)
        return dx, r
    return dx


class StateError(RuntimeError):
    """A state left its mathematical domain; the run is stopped and the reason stored (never clipped)."""


def step_day(m: ModelV3, x, u: dict, day: int, rtol=1e-9, atol=1e-11):
    """Integrate one day with constant inputs. Returns new state and diagnostics."""
    sol = solve_ivp(rhs, (day, day + 1), x, method="RK45", rtol=rtol, atol=atol, args=(u, m))
    if not sol.success:
        raise StateError(f"solver failed on day {day}: {sol.message}")
    xn = sol.y[:, -1]
    try:
        check_domain(xn[:5], day + 1)
    except Exception as e:  # DomainError
        raise StateError(str(e))
    if not np.all(np.isfinite(xn)) or np.any(xn[I_S] <= 0) or xn[I_M] <= 0:
        raise StateError(f"strength or M left domain on day {day + 1}")
    _, r = rhs(day + 1.0, xn, u, m, full=True)
    R = xn[I_L] - xn[I_M]
    return xn, dict(EE=r["EE"], BW=r["BW"], H=r["H"], energy_residual=r["energy_residual"], R=R, p=r["p"])


def reference_M_path(m: ModelV3, x0, u_ref: dict, weeks: int = 104):
    """FG-P3-006 E8: M along T_M under constant reference inputs (g = g_M = 1). With g_M = 1, T_M = t/7 weeks; dM/dT_M of the
    accretion term does not depend on g_M, so the table is valid for any exposure pacing."""
    u = dict(u_ref, g=np.ones(3), gM=1.0)
    tt = np.arange(0, weeks * 7 + 1, 7.0)
    sol = solve_ivp(rhs, (0.0, tt[-1]), np.asarray(x0, float), method="RK45", rtol=1e-8, atol=1e-10, t_eval=tt, args=(u, m))
    if not sol.success:
        raise StateError(f"reference M path failed: {sol.message}")
    return sol.y[I_TM], sol.y[I_M]


def outcomes_latent(m: ModelV3, x) -> dict:
    W = float(body_weight(x[I_F], x[I_L], x[I_G], x[I_ECF], m.hall))
    return dict(W=W, FM=float(x[I_F]), SMM=float(x[I_M]), R=float(x[I_L] - x[I_M]), L=float(x[I_L]),
                **{f"S_{l}": float(s) for l, s in zip(LIFTS, x[I_S])})


def latella_kg_slope(fixed: dict, age: float, bw: float, male: float, centring: dict) -> float:
    """d(prediction)/d(ltm) of Latella's kg model y ~ ltm*A*male*W at a person's covariates (fixed effects only)."""
    A, W = age - centring["age"], bw - centring["bw"]
    terms = {"ltm": 1.0, "ltm:A": A, "ltm:male": male, "ltm:A:male": A * male, "ltm:W": W, "ltm:A:W": A * W,
             "ltm:male:W": male * W, "ltm:A:male:W": A * male * W}
    return float(sum(fixed[k] * v for k, v in terms.items()))


def model_hash(m: ModelV3) -> str:
    st = m.strength
    sd = dict(scale=st.scale, c=st.c.tolist(), **({"beta": st.beta.tolist(), "V_ref": st.V_ref} if st.scale == "log" else {"b": st.b.tolist()}))
    if st.scale == "log" and st.a != 0.0:
        sd.update(a=st.a, b_N=st.b_N.tolist(), M_ref_end=float(st.M_ref[-1]))
    d = dict(base=asdict(m.base), strength=sd,
             smm=None if m.smm is None else asdict(m.smm), r_M=m.r_M)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()[:16]
