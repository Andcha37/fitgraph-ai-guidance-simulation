"""FG-RESET-001: minimal physiology of the reference path (docs/fg_reset_001_prereg.md section 2).

State X = (F, L, G, ECF, AT, M, S_b, S_s, S_d, T_b, T_s, T_d, T_M), same order as system_v3 (t in days).

    Hall 2011        physiology_hall.rates with delta_eff = delta_base + E_ex / W and the accretion H charged to fat
                     (rho_F F' = (1 - p) Q - rho_L H, rho_L L' = p Q + rho_L H): a partition shift, no extra energy.
    SMM              M' = r_M (L' - H) + H,  r_M = M0 / L0
                     H  = g_M h(T_M),  T_M' = g_M / 7,  g_M = f_h(V_M) / f_h(V_B),  f_h(V) = sqrt(V + 1) - 1
                     h  = k_M exp(-T_M / tau_M)            shape 'exp'    (existing candidate)
                        = k_M c_M / (T_M + c_M)            shape 'loglin' (Steele-type linear-log candidate)
    strength         S_j' = S_j beta_j T_j' / (T_j + c_j),  T_j' = g_j / 7,  g_j = wbar_L,j f_s(V_j) / f_s(V_ref),  f_s(V) = V / (V + 1)
    observation      A_j = S_j exp(q_sleep_j + q_caf_j)  (session only; never changes the state)

FG-RESET-001-R1 (docs/fg_reset_001_r1_prereg.md section 2):
    load -> strength     w_L(rho): Lopez 2021 NMA categories (<60 %, 60-79 % = reference, >= 80 %1RM), existing E7 ratios
    reps/load -> SMM     g_M = f_RIR(RIRbar) f_h(V_M) / f_h(V_B),  f_RIR = exp(b_R (RIRbar - RIR_B)),  b_R Robinson 2024
    protein -> SMM       H = g_M h(T_M) f_P(Pbar_7),  f_P = exp(alpha_P (min(Pbar_7, P*) - min(P_B, P*))),  P* Morton 2018
Nothing else acts on the state: no SMM -> strength term, no sleep / caffeine growth or partition term, no decay.
Symbols: a parameter whose value is not identified is None here; `require` refuses to run with a None unless a labelled
technical fixture is supplied (outputs then carry the fixture label and are not results).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.integrate import solve_ivp

from physiology_hall import HallParams, Baseline, rates, body_weight, check_domain
import p3_006_paths as px

DPW = 7.0
LIFTS = ("bench", "squat", "deadlift")
N_STATE = 13
I_F, I_L, I_G, I_ECF, I_AT, I_M = 0, 1, 2, 3, 4, 5
I_S = slice(6, 9)
I_T = slice(9, 12)
I_TM = 12


class Unidentified(RuntimeError):
    """A reference-path parameter is a symbol (not identified); the run is refused."""


def f_s(V):
    V = np.asarray(V, float)
    return V / (V + 1.0)


def f_h(V):
    V = np.asarray(V, float)
    return np.sqrt(V + 1.0) - 1.0


@dataclass
class Symbols:
    """Reference-path parameters that are not identified (prereg section 2). None = symbol."""
    V_ref: float | None = None          # strength dose normalisation (fractional sets / week / lift)
    V_B: float | None = None            # SMM dose normalisation: Benito SMM studies' weekly fractional sets / muscle group
    smm_shape: str | None = None        # 'exp' | 'loglin' (set from R2; None if neither passes)
    smm_shape_par: float | None = None  # tau_M (exp) or c_M (loglin), weeks
    k_M: float | None = None            # kg/day at g_M = 1 (Benito level, solved for the shape parameter)
    RIR_B: float | None = None          # SMM anchor: mean proximity to failure of the level-anchor training (R1)
    P_B: float | None = None            # SMM anchor: protein g/kg/d of the level-anchor population (R1)
    alpha_P: float | None = None        # protein -> accretion coefficient (Morton 2018 form); unidentified (R1)
    fixture_label: str | None = None    # non-None only for technical fixtures (outputs are not results)
    # ---- FG-RESET-001-R2 reparameterised form (docs/fg_reset_001_r2_prereg.md E1): form = 'r2'
    #   strength  g = wbar f_s(V) (no V_ref), S' = S beta T'/(T + c_S)      c_S in dose-weeks (= c f_s(V_ref))
    #   SMM       g_M = exp(b_R RIRbar) f_h(V_M) (no V_B, RIR_B), H = kappa g_M f_P h(T_M; c_M), stored in k_M / smm_shape_par
    #   protein   f_P = exp(alpha_P (min(P7, P*) - min(P_cal, P*))), P_cal stored in P_B (calibration population's protein)
    form: str = "r1"
    c_S: float | None = None
    status: dict = field(default_factory=dict)   # parameter -> status class (prereg section 1)
    # ---- pre-main step 2 (docs/fg_reset_001_s2_prereg.md S2-2): detraining on existing states; None = no decay (S1 equations)
    tau_S: float | None = None          # weeks: strength gain since start decays as exp(-t / tau_S) while g_j = 0
    tau_M: float | None = None          # weeks: SMM above M(0) and the accretion potential decay with tau_M while g_M = 0
    beta_scale: float = 1.0             # strength scale scenario (R2 free-scale diagnostic); 1 = OPL reference
    # ---- R6-C C4 (docs/fg_reset_001_r6c_c4_m07_prereg.md + amendment A1); None = existing strength law
    c4_law: str | None = None           # lambda scenario in calibration/fg_r6c_c4_lambda_b.json: 'main', 'S1_step30', ...
    c4_variant: str = "P"               # 'P' (c kept, beta_tr + lambda) | 'O' (OPL c and delta0, literal prereg) | 'E' (A2, adopted)

    R1_NAMES = ("V_ref", "V_B", "smm_shape", "smm_shape_par", "k_M", "RIR_B", "P_B", "alpha_P")
    R2_NAMES = ("c_S", "smm_shape", "smm_shape_par", "k_M", "P_B", "alpha_P")

    def missing(self) -> list[str]:
        names = self.R2_NAMES if self.form == "r2" else self.R1_NAMES
        miss = [k for k in names if getattr(self, k) is None]
        miss += [k for k, v in self.status.items() if v == "none"]
        return miss


def require(sym: Symbols, names) -> None:
    miss = [n for n in names if getattr(sym, n) is None]
    if miss:
        raise Unidentified(f"unidentified reference-path parameters: {miss}")


def dose_strength(V, V_ref: float):
    if V_ref is None:
        raise Unidentified("V_ref")
    if np.any(np.asarray(V) < 0):
        raise ValueError("V >= 0")
    return f_s(V) / f_s(V_ref)


def dose_strength_r2(V):
    """R2: unnormalised strength dose f_s(V) (V_ref absorbed into c_S)."""
    if np.any(np.asarray(V) < 0):
        raise ValueError("V >= 0")
    return f_s(V)


def dose_smm_r2(V: float, rir_mean: float) -> float:
    """R2: unnormalised SMM dose exp(b_R RIRbar) f_h(V) (V_B and RIR_B absorbed into kappa and c_M)."""
    if V < 0:
        raise ValueError("V >= 0")
    return float(math.exp(B_RIR_HYP * rir_mean) * f_h(V))


def dose_smm(V, V_B: float):
    if V_B is None:
        raise Unidentified("V_B")
    if np.any(np.asarray(V) < 0):
        raise ValueError("V >= 0")
    return float(f_h(V) / f_h(V_B))


# ------------------------------------------------------------------ R1: load, proximity to failure, protein
# Lopez et al. 2021 MSSE (PMC8126497) NMA on 1RM: SMD vs control converted to ratios of mean change with the Currier 2023
# low-load anchor (existing E7 transfer, equal change SDs). Category limits are the source's own; no interpolation.
W_LOAD_LOW, W_LOAD_HIGH = 1.123 / 1.463, 1.723 / 1.463
LOAD_LIMITS = (0.60, 0.80)
# Robinson et al. 2024 OSF 7knsj, existing local WLS (calibration/p3_007_estimates.json P3_E7): hypertrophy lnRR slope per
# RIR / mean lnRR = -0.103 (CI excludes 0). Strength slope and both load slopes: CI includes 0 -> not reflected.
B_RIR_HYP = -0.10304719587794452
P_STAR = 1.62                           # Morton 2018 BJSM breakpoint, g/kg/d


def w_load(rho: float) -> float:
    """Lopez 2021 load category of a set (rho = load / 1RM) -> relative strength adaptation (moderate = 1)."""
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("relative load must be > 0")
    return W_LOAD_LOW if rho < LOAD_LIMITS[0] else (1.0 if rho < LOAD_LIMITS[1] else W_LOAD_HIGH)


def f_rir(rir_mean: float, RIR_B: float | None) -> float:
    if RIR_B is None:
        raise Unidentified("RIR_B (SMM anchor)")
    return math.exp(B_RIR_HYP * (rir_mean - RIR_B))


def f_protein(P7: float, alpha_P: float | None, P_B: float | None) -> float:
    if alpha_P is None or P_B is None:
        raise Unidentified("alpha_P / P_B")
    if not np.isfinite(P7) or P7 < 0:
        raise ValueError("protein g/kg must be >= 0")
    return math.exp(alpha_P * (min(P7, P_STAR) - min(P_B, P_STAR)))


def h_shape(TM: float, shape: str, par: float, k_M: float) -> float:
    if shape == "exp":
        return k_M * math.exp(-TM / par)
    if shape == "loglin":
        return k_M * par / (TM + par)
    raise ValueError(shape)


def delta_M_H_integral(T_week, shape: str, par: float, k_M: float):
    """Accumulated accretion at g_M = 1 after T weeks (diagnostic; the total SMM change also has r_M (L' - H))."""
    T = np.asarray(T_week, float)
    if shape == "exp":
        return DPW * k_M * par * (1.0 - np.exp(-T / par))
    return DPW * k_M * par * np.log1p(T / par)


@dataclass
class ModelR:
    base: Baseline
    beta: np.ndarray                    # per lift, OPL fixed effects at (sex, age, W0)
    c: np.ndarray                       # per lift, weeks (OPL profile)
    r_M: float                          # M0 / L0
    smm_shape: str | None               # None -> H = 0 (only allowed in code tests / reduction checks)
    smm_par: float | None
    k_M: float | None
    hall: HallParams = field(default_factory=HallParams)
    tau_S: float | None = None          # S2 detraining (weeks); None = no decay
    tau_M: float | None = None
    M_ref: float | None = None          # person's start SMM (required when tau_M is set)
    # ---- R6-C C4 (docs/fg_reset_001_r6c_c4_m07_prereg.md, amendment A1); None = existing law (hashes unchanged)
    c4: str | None = None               # 'P' (c kept, beta = beta_tr, + lambda) | 'O' (OPL c, delta0, generalised detraining)
    age0: float | None = None           # age at day 0 (years); current age = age0 + t / 365.25
    lam_kind: str | None = None         # 'lin30' | 'lin40' | 'step30'
    lam_par: np.ndarray | None = None   # per lift: slope kappa (lin) or level lambda_H (step), per year, log units (size applied)
    delta0: np.ndarray | None = None    # per lift, per reference-dose year (variant O only)
    # ---- R6-C C4-RCT-A2 variant E (docs/fg_reset_001_r6c_c4_rct_a2_prereg.md section 7): f(T) = A (1 - exp(-k T)), T in dose-weeks
    growth_A: float | None = None       # ln units (empirical 52-week-range asymptote, not a physiological limit)
    growth_k: float | None = None       # per dose-week

    def __post_init__(self):
        self.beta = np.asarray(self.beta, float)
        self.c = np.asarray(self.c, float)
        if self.beta.shape != (3,) or self.c.shape != (3,) or np.any(self.c <= 0):
            raise ValueError("beta, c shape (3,), c > 0")
        if not 0.0 < self.r_M < 1.0:
            raise ValueError("0 < r_M < 1 (M0 < L0)")
        for k in ("tau_S", "tau_M"):
            v = getattr(self, k)
            if v is not None and not (np.isfinite(v) and v > 0):
                raise ValueError(f"{k} must be None or > 0")
        if self.tau_M is not None and (self.M_ref is None or self.smm_shape != "loglin"):
            raise ValueError("tau_M needs M_ref and the loglin SMM shape")
        if self.c4 is not None:
            if self.c4 not in ("P", "O", "E") or self.age0 is None or self.lam_kind not in ("lin30", "lin40", "step30") or self.lam_par is None:
                raise ValueError("c4 needs c4 in {P, O, E}, age0, lam_kind, lam_par")
            self.lam_par = np.asarray(self.lam_par, float)
            if self.lam_par.shape != (3,) or np.any(self.lam_par < 0):
                raise ValueError("c4 lam_par shape (3,), >= 0")
            if self.c4 == "E" and not (self.growth_A is not None and self.growth_k is not None and self.growth_A > 0 and self.growth_k > 0):
                raise ValueError("c4 'E' needs growth_A > 0 and growth_k > 0")
            if self.c4 == "O":
                self.delta0 = np.asarray(self.delta0, float)
                if self.delta0.shape != (3,):
                    raise ValueError("c4 'O' needs delta0 shape (3,)")

    def x0(self, S0, M0) -> np.ndarray:
        b = self.base
        if not np.isfinite(M0) or M0 <= 0:
            raise ValueError("M0 must be finite and > 0")
        return np.array([b.F0, b.L0, b.G0, b.ECF0, 0.0, M0, *S0, 0.0, 0.0, 0.0, 0.0], float)

    def H_of(self, TM: float, gM: float, fP: float = 1.0) -> float:
        if gM == 0.0 or self.smm_shape is None:
            return 0.0
        return gM * fP * h_shape(TM, self.smm_shape, self.smm_par, self.k_M)


WPY = 52.1775
DPY = 365.25


def c4_lambda(m: ModelR, t: float) -> np.ndarray:
    """Ageing rate per lift (per year, log units) at the current age age0 + t/DPY (R6-C C4)."""
    a = m.age0 + t / DPY
    if m.lam_kind == "lin30":
        return m.lam_par * max(a - 30.0, 0.0)
    if m.lam_kind == "lin40":
        return m.lam_par * max(a - 40.0, 0.0)
    return m.lam_par * (1.0 if a > 30.0 else 0.0)


class C4Limit(RuntimeError):
    """Variant O: the training function stopped rising (f'(T) <= 0, T >= T*); recorded, never clipped."""


def _rhs_c4(t, x, g, dT, m: ModelR, dx):
    lam = c4_lambda(m, t) / DPY
    if m.c4 == "E":                                              # A2 variant E: f = A (1 - e^{-kT}), f' = A k e^{-kT} > 0
        T = x[I_T]                                               # not clipped; T >= 0 is checked in step_day
        ekt = np.exp(-m.growth_k * T)
        fp_ = m.growth_A * m.growth_k * ekt
        if m.tau_S is not None:                                  # generalised detraining: gain e^f - 1 decays as exp(-t / tau_S)
            f = m.growth_A * (1.0 - ekt)
            dec = -(1.0 - np.exp(-f)) / (DPW * m.tau_S * fp_)
            dT = np.where((g == 0.0) & (T > 0.0), dec, dT)      # T = 0 and g = 0 -> T' = 0
        dx[I_S] = x[I_S] * (fp_ * dT - lam)
        return dT
    if m.c4 == "P":                                              # amendment A1 variant P: S2 law with beta_tr, minus lambda
        dx[I_S] = x[I_S] * (m.beta * dT / (x[I_T] + m.c) - lam)
        return dT
    T = np.maximum(x[I_T], 0.0)                                  # variant O: f(T) = beta ln(1 + T/c) + delta0 T / WPY
    fp_ = m.beta / (T + m.c) + m.delta0 / WPY
    if np.any(fp_ <= 0.0):
        j = int(np.argmax(fp_ <= 0.0))
        raise C4Limit(f"c4: T* reached ({LIFTS[j]}, day {t:.3f})")
    if m.tau_S is not None:
        f = m.beta * np.log1p(T / m.c) + m.delta0 * T / WPY
        dec = -(1.0 - np.exp(-f)) / (DPW * m.tau_S * fp_)
        dT = np.where((g == 0.0) & (T > 0.0), dec, dT)
    dx[I_S] = x[I_S] * (fp_ * dT - lam)
    return dT


def rhs(t, x, u: dict, m: ModelR, full: bool = False):
    BW = body_weight(x[I_F], x[I_L], x[I_G], x[I_ECF], m.hall)
    g = np.asarray(u.get("g", np.zeros(3)), float)
    gM = float(u.get("gM", 0.0))
    if np.any(g < 0) or gM < 0:
        raise ValueError("exposure rates must be >= 0")
    fP = float(u.get("fP", 1.0))
    if fP <= 0:
        raise ValueError("f_P must be > 0")
    H = m.H_of(x[I_TM], gM, fP)
    dTM = gM / DPW
    if gM == 0.0 and m.tau_M is not None:                       # S2 detraining (SMM): gain above M_ref and potential decay
        H = -max(x[I_M] - m.M_ref, 0.0) / (DPW * m.tau_M)
        TM = max(x[I_TM], 0.0)
        dTM = -(TM + m.smm_par) * math.log1p(TM / m.smm_par) / (DPW * m.tau_M)
    uh = dict(EI=u["EI"], CI=u["CI"], H=H, delta=u.get("delta", m.base.delta) + u.get("E_ex", 0.0) / BW)
    r = rates(x[:5], uh, m.base, m.hall)
    dx = np.empty(N_STATE)
    dx[:5] = r["dx"]
    dx[I_M] = m.r_M * (r["dx"][1] - H) + H
    dT = g / DPW
    if m.c4 is not None:
        if m.c4 == "P" and m.tau_S is not None:                 # S2 detraining formula, unchanged, with beta = beta_tr (> 0)
            T = np.maximum(x[I_T], 0.0)
            bpos = m.beta > 0
            bsafe = np.where(bpos, m.beta, 1.0)
            u_rel = ((T + m.c) / m.c) ** bsafe - 1.0
            dec = -u_rel * (T + m.c) / (DPW * m.tau_S * bsafe * (1.0 + u_rel))
            dT = np.where((g == 0.0) & bpos, dec, dT)
        dT = _rhs_c4(t, x, g, dT, m, dx)
    elif m.tau_S is not None:                                     # S2 detraining (strength): gain u decays as exp(-t / tau_S)
        # only lifts with beta > 0 have a training gain to lose; beta <= 0 (OPL age decline) keeps the S1 law (S2 results, deviation 1)
        T = np.maximum(x[I_T], 0.0)
        bpos = m.beta > 0
        bsafe = np.where(bpos, m.beta, 1.0)
        u_rel = ((T + m.c) / m.c) ** bsafe - 1.0
        dec = -u_rel * (T + m.c) / (DPW * m.tau_S * bsafe * (1.0 + u_rel))
        dT = np.where((g == 0.0) & bpos, dec, dT)
    if m.c4 is None:
        dx[I_S] = x[I_S] * m.beta * dT / (x[I_T] + m.c)
    dx[I_T] = dT
    dx[I_TM] = dTM
    if full:
        return dx, dict(r, H=H, BW=BW)
    return dx


class StateError(RuntimeError):
    """A state left its domain; the run stops and the reason is stored (never clipped)."""


def step_day(m: ModelR, x, u: dict, day: int, rtol=1e-9, atol=1e-11):
    try:
        sol = solve_ivp(rhs, (day, day + 1), x, method="RK45", rtol=rtol, atol=atol, args=(u, m))
    except C4Limit as e:                                         # R6-C C4 variant O domain limit -> recorded run failure
        raise StateError(str(e))
    if not sol.success:
        raise StateError(f"solver failed on day {day}: {sol.message}")
    xn = sol.y[:, -1]
    try:
        check_domain(xn[:5], day + 1)
    except Exception as e:
        raise StateError(str(e))
    if m.c4 == "E" and np.any(xn[I_T] < 0.0):
        raise StateError(f"c4 E: cumulative dose T < 0 on day {day + 1}")
    if not np.all(np.isfinite(xn)) or np.any(xn[I_S] <= 0) or xn[I_M] <= 0:
        raise StateError(f"strength or M left domain on day {day + 1}")
    if xn[I_M] > xn[I_L]:
        raise StateError(f"M > L on day {day + 1} (SMM above lean mass)")
    _, r = rhs(day + 1.0, xn, u, m, full=True)
    return xn, dict(EE=r["EE"], BW=r["BW"], H=r["H"], energy_residual=r["energy_residual"], p=r["p"])


def outcomes(m: ModelR, x) -> dict:
    W = float(body_weight(x[I_F], x[I_L], x[I_G], x[I_ECF], m.hall))
    return dict(W=W, FM=float(x[I_F]), SMM=float(x[I_M]), FFM=W - float(x[I_F]), L=float(x[I_L]),
                **{f"S_{l}": float(s) for l, s in zip(LIFTS, x[I_S])})


def stored_energy(x, p: HallParams = HallParams()) -> float:
    return p.rho_F * x[I_F] + p.rho_L * x[I_L] + p.rho_G * x[I_G]


def model_hash(m: ModelR) -> str:
    d = dict(base=asdict(m.base), beta=m.beta.tolist(), c=m.c.tolist(), r_M=m.r_M, smm=[m.smm_shape, m.smm_par, m.k_M])
    if m.tau_S is not None or m.tau_M is not None:              # S2 keys only when set, so S1 hashes are unchanged
        d["detraining"] = [m.tau_S, m.tau_M, m.M_ref]
    if m.c4 is not None:                                        # R6-C C4 keys only when set
        d["c4"] = [m.c4, m.age0, m.lam_kind, np.asarray(m.lam_par).tolist(), None if m.delta0 is None else np.asarray(m.delta0).tolist()]
        if m.c4 == "E":
            d["c4_growth"] = [m.growth_A, m.growth_k]
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ observation layer (session only)
def q_sleep(h_prev: float, mu_h: float, sd_h: float) -> np.ndarray:
    """Craven 2022 body-region step at <= 6 h, centred on the person's habitual expectation (existing px.q_sleep)."""
    return px.q_sleep(h_prev, mu_h, sd_h, "region")


# R2 (prereg E4): the R1 statement "no study" is corrected. Existing estimate FG-P3-007 P4_E5: Ferreira 2022 ES ratio
# deadlift / squat at 6 mg/kg (1.154) x Grgic squat +2.8 % = +3.23 % at the plateau exposure (transfer).
CAF_DEADLIFT_REFLECTED = True


def q_caf_level(C: float, S_bench: float) -> np.ndarray:
    """Grgic squat +2.8 %, bench +2.01 kg at the plateau exposure (>= 3 mg/kg at 60 min), linear below.
    Deadlift (R2): squat % x Ferreira 2022 ES ratio (px 'deadlift_ferreira')."""
    return px.q_caf_level(C, S_bench, "deadlift_ferreira" if CAF_DEADLIFT_REFLECTED else "none")


def q_caf(C_today: float, C_hab: float, S_bench: float) -> np.ndarray:
    if C_today == C_hab:
        return np.zeros(3)
    return q_caf_level(C_today, S_bench) - q_caf_level(C_hab, S_bench)
