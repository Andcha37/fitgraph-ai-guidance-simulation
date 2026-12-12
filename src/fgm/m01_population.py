"""M01 Population (R6-M). Runs once per person, before both worlds.

Input:  one generated person row (PopulationSample) of the existing generator, person index, seed, symbols, OPL fits,
        nutrition parameters, behaviour parameters
Output: (PersonSetup dict, info) or (None, info with the failure reason): traits C, Hall baseline, initial 13-state X0,
        person parameters (beta, c, r_M, ...), usual intake, base activity, observation-layer reference values
Code:   `setup_person`, `usual_energy`, `bv_expected_carb_share` moved from fg_reset_engine (re-exported there).
        Population sources: synthetic demo (pilot_engine.demo_population) and local KNHANES (fg_s3_population); the
        generator files (generate_population_v2, population_generator, smm_model, strength_*, nutrition_joint, caffeine_v2)
        are unchanged.
"""
from __future__ import annotations

import dataclasses
import json
import os
import math

import numpy as np

import behaviour_v2 as bv
import fg_reset_physio as fp
import p3_005_params as pp
import p3_006_paths as px
import system_v3 as s3  # (OPL person mapping only)
from energy_baseline import faucon_ecf, FAUCON_M6
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal
from fgm.contracts import SESSION_H
from fgm.m02_base_behaviour import _bp_v2


def demo_population(n: int, seed: int):
    import pilot_engine as pe
    return pe.demo_population(n, seed)


def knhanes_population(n: int, seed: int):
    import fg_s3_population as kp       # local real-data parameters; rows stay local
    return kp.knhanes_population(n, seed)


def usual_energy(row: dict, params: dict, crn: bv.CRN) -> dict:
    """Usual macro energy E_u (kcal/d) of one person from the generator's existing N1 model (R1, D2).

    The same normal-conditional split as nutrition_joint.usual_composition, applied to the first N1 component (log E_macro):
        mu = design(age, W) B_E,  r = log(4C + 4P + 9F) of the generated single day - mu,
        s2 = N1 residual variance, R = within/between variance ratio of energy (Seoul 2013 Table 3, pp.VR_SEOUL),
        log E_u = mu + r / (1 + R) + sqrt(s2 / (1 + R) * R / (1 + R)) z,   z keyed CRN ('trait', 'usualE').
    The single day is never taken as usual intake; the between-person spread of log E_u equals sigma_b^2."""
    import nutrition_joint as nj
    s = int(row["sex"])
    m = params["by_sex"][str(s)]["N1"]
    B = np.array(m["coef"])[:, 0]
    s2 = float(np.diag(np.array(m["resid_cov"]))[0])
    R = float(pp.VR_SEOUL["M" if s == 1 else "F"]["energy"])
    C, Pg, F = (float(row[c]) for c in ("N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday"))
    Em_day = 4 * C + 4 * Pg + 9 * F
    if not Em_day > 0:
        raise ValueError("generated single-day macro energy must be > 0")
    mu = float((nj.design([float(row["age"])], [float(row["HE_wt"])]) @ B)[0])
    r = math.log(Em_day) - mu
    sb2 = s2 / (1.0 + R)
    logEu = mu + r / (1.0 + R) + math.sqrt(sb2 * R / (1.0 + R)) * crn.z("trait", "usualE")
    return dict(E_u=math.exp(logEu), Em_singleday=Em_day, mu=mu, r=r, R=R, sd_within=math.sqrt(s2 * R / (1.0 + R)))


def bv_expected_carb_share(tr) -> float:
    import pilot_engine as pe                  # helper only (Gauss-Hermite mean of the carbohydrate share)
    return pe.expected_carb_share(tr)


def pal_conditional(sex: str, age: float, z: float, L: float, u: float) -> tuple[float, str]:
    """R6-C C3: PAL_total = m + s Z, Z ~ N(0, 1) truncated to [-b, b] (Han 2023, existing), conditioned on PAL_total >= L.
    The existing draw Z = T(z) is kept when feasible; otherwise Z ~ N(0, 1) truncated to [max(-b, z_L), b] by inverse CDF with
    the new uniform u; z_L >= b (no mass) -> 'infeasible'. Kept or redrawn, Z has the law of N(0, 1) on [max(-b, z_L), b]."""
    from scipy.special import ndtr, ndtri
    m, sd = pp.PAL_HAN2023[(sex, "20-39" if age < 40 else "40-64")]
    b = pp.PAL_TRUNC_SD
    pal = pp.pal_total_v2(sex, age, z, "han2023", "truncnorm")
    if pal >= L:
        return pal, "kept"
    zL = (L - m) / sd
    if zL >= b:
        return float("nan"), "infeasible"
    lo, hi = ndtr(max(-b, zL)), ndtr(b)
    zz = float(ndtri(lo + u * (hi - lo)))
    return max(L, m + sd * zz), "redrawn"


def setup_person(row: dict, idx: int, seed: int, sym: fp.Symbols, opl: dict, nut_params: dict | None,
                 beh=None) -> tuple[dict | None, dict]:
    bp = _bp_v2(beh.pi0 if beh is not None else None)
    c3 = bool(getattr(beh, "c3_initial_constraint", False))
    if c3:
        bp = dataclasses.replace(bp, c3_initial_constraint=True)
    crn = bv.CRN(seed, idx)
    try:
        tr = bv.make_traits(row, crn, bp)
    except bv.MissingInput as e:                                 # R6-C F2: missing row input -> reported failure
        return None, dict(pid=row.get("pid"), idx=idx, failure=str(e))
    male = tr.sex == "M"
    BW, F0 = float(row["HE_wt"]), float(row["FM"])
    info = dict(pid=tr.pid, idx=idx, sex=tr.sex, age=tr.age, n0=tr.n0)
    if tr.composition_status != "n1_usual":
        return None, dict(info, failure="composition_missing")
    if nut_params is None:
        return None, dict(info, failure="nutrition_params_missing")          # no PAL x RMR fallback (R1, D2)
    hp = HallParams()
    ECF0 = float(faucon_ecf(male, BW, tr.height_cm, tr.age)) + FAUCON_M6["bias_iqr_L"] / 1.349 * crn.z("trait", "ecf")
    rmr = mifflin_rmr_kcal(male, BW, tr.height_cm, tr.age) * KCAL
    pal_tot = pp.pal_total_v2(tr.sex, tr.age, crn.z("trait", "pal"), "han2023", "truncnorm")
    pb0 = bv.base_plan(tr, 0, crn, bp)
    n_sets = sum(pb0.sets.values()) * bp.session_inclusion                     # expected sets per session (R3: per-session inclusion)
    sq_dl = sum(v for ex, v in pb0.sets.items() if ex in ("barbell_back_squat", "barbell_deadlift")) * bp.session_inclusion
    met, code = pp.session_met(sq_dl, n_sets, False)
    E_ex_ref = tr.n0 * pp.session_energy_kj_age(code, met, BW, n_sets * pp.set_minutes(pp.DEFAULT_REST_S), tr.age, bp.met_replaced, True) / 7.0
    pal_status = "independent"
    if c3:                                                  # R6-C C3: PAL_total | E_ex,ref on the feasible region (prereg 4.2)
        L = (1.0 + E_ex_ref / rmr) / (1.0 - hp.beta_TEF)
        pal_tot, pal_status = pal_conditional(tr.sex, tr.age, crn.z("trait", "pal"), L, crn.u("trait", "pal_c3"))
        if pal_status == "infeasible":
            return None, dict(info, failure="C3: no feasible PAL_total", pal_lower_bound=L)
    pal_base = pal_tot - E_ex_ref / ((1.0 - hp.beta_TEF) * rmr)
    if pal_base < 1.0 / (1.0 - hp.beta_TEF) - (1e-12 if c3 else 0.0):
        return None, dict(info, failure="habitual exercise energy exceeds PAL_total")
    gap = float(row.get("N_energy_discrepancy") or 0.0) / float(row["N_Emacro_singleday"]) if row.get("N_Emacro_singleday") else 0.0
    ue = usual_energy(row, nut_params, crn)
    if abs(ue["sd_within"] - tr.intake_w_sd[0]) > 1e-6:
        raise ValueError("within-person SD of log E differs from the generator's N_w_sd_logE")
    E_u_rec = ue["E_u"] * (1.0 + gap)                       # usual recorded kcal (the recorded gap is kept)
    EI_b = E_u_rec * KCAL                                    # A-H1: usual intake is weight-stable at t = 0
    qC = bv_expected_carb_share(tr)
    CI_b = qC * ue["E_u"] * KCAL                             # expected carbohydrate energy 4 x C g (gap excluded; D7)
    try:
        base = make_baseline(F0=F0, G0=0.5, ECF0=ECF0, BW0=BW, EI_b=EI_b, CI_b=CI_b, delta=delta_from_pal(pal_tot, rmr, BW))
    except ValueError as e:
        return None, dict(info, failure=f"baseline: {e}")
    M0 = row.get("SMM_kg")
    if M0 is None or not np.isfinite(M0):
        M0 = row.get("SMM_est_provisional_kg")
    M0 = float(M0) if M0 is not None else float("nan")
    if not np.isfinite(M0) or not 0 < M0 < base.L0:
        return None, dict(info, failure=f"M0 {M0} not in (0, L0)")
    S0 = np.array([float(row[f"latent_e1rm_{l}_kg"]) for l in fp.LIFTS])
    if not np.all(np.isfinite(S0)) or np.any(S0 <= 0):
        return None, dict(info, failure="latent strength missing")
    sk = "M" if male else "F"
    beta = [s3.opl_person_beta(opl[f"{sk}_{l}"], int(row["sex"]), l, tr.age, BW, S0[j], "fixed", None, 0.0)["beta"] for j, l in enumerate(fp.LIFTS)]
    c = [opl[f"{sk}_{l}"]["c_best_week"] for l in fp.LIFTS]
    if sym.form == "r2":
        c = [float(v) for v in sym.c_S] if np.ndim(sym.c_S) else [float(sym.c_S)] * 3   # R2: dose-weeks (V_ref absorbed)
    beta = [float(b) * float(getattr(sym, "beta_scale", 1.0)) for b in beta]      # S2 scenario only; 1.0 = OPL reference
    c4kw, c4info = {}, {}
    if getattr(sym, "c4_law", None) is not None:                 # R6-C C4: beta_tr(age) + lambda(age); OPL log-only beta kept in info
        c4kw, c4info = c4_params(sym.c4_law, sym.c4_variant, sk, tr.age)
        if c4info.get("failure"):
            return None, dict(info, failure=c4info["failure"])
        c4info["beta_opl_log_only"], c4info["c_before"] = beta, c
        if "beta" in c4kw:                                       # P / O; variant E has no beta (OPL beta kept in the model, unused)
            beta = c4kw.pop("beta")
        if sym.c4_variant == "O":
            c = c4kw.pop("c")
    model = fp.ModelR(base=base, beta=beta, c=c, r_M=M0 / base.L0, smm_shape=sym.smm_shape, smm_par=sym.smm_shape_par, k_M=sym.k_M,
                      tau_S=sym.tau_S, tau_M=sym.tau_M, M_ref=M0 if sym.tau_M is not None else None, **c4kw)
    info.update(c4info)
    hab = [(h, tr.caffeine_mg / len(tr.caffeine_times_h)) for h in tr.caffeine_times_h] if tr.caffeine_mg > 0 else []
    ref = dict(mu_h=tr.sleep_mean_h, sd_h=bp.sleep_ar_sd_h, C_hab=px.c_star(hab, SESSION_H, BW))
    delta_tot = delta_from_pal(pal_tot, rmr, BW)
    delta_base = delta_from_pal(pal_base, rmr, BW)
    info.update(BW0=BW, F0=F0, M0=M0, L0=base.L0, S0=S0.tolist(), beta=beta, c=c, EI_b=EI_b, E_u_kcal=ue["E_u"],
                E_u_recorded_kcal=E_u_rec, Em_singleday_kcal=ue["Em_singleday"], pal_total=pal_tot, pal_x_rmr_kcal=pal_tot * rmr / KCAL,
                delta_total=delta_tot, delta_base=delta_base, E_ex_ref_kj_per_day=E_ex_ref, gap_ratio=gap, K=base.K,
                p_exec=tr.p_exec, p_exec_redrawn=tr.p_exec_redrawn, pal_status=pal_status, n_plan_mean=tr.n_plan_mean,
                model_hash=fp.model_hash(model))
    return dict(model=model, traits=tr, S0=S0, M0=M0, BW0=BW, x0=model.x0(S0, M0), delta_base=delta_base, bp=bp, form=sym.form,
                gap=gap, ref=ref, pid=tr.pid, E_u=ue["E_u"], E_u_rec=E_u_rec, E_ex_ref=E_ex_ref), info


C4_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "calibration", "fg_r6c_c4_lambda_b.json")
A2_JSON = os.path.join(os.path.dirname(C4_JSON), "fg_r6c_c4_rct_a2.json")
_C4_CACHE: dict = {}


def c4_params(scenario: str, variant: str, sk: str, age: float) -> tuple[dict, dict]:
    """R6-C C4 parameters for one person from calibration/fg_r6c_c4_lambda_b.json (no other source, no arbitrary value).
    beta_tr = b0 + b1 (age - 40)/10 and c, delta0 from the fit made under the same lambda scenario."""
    if not _C4_CACHE:
        _C4_CACHE.update(json.load(open(C4_JSON, encoding="utf-8"))["results"])
    import fg_r6c_c4_lambda_b as lb
    beta, c, d0 = [], [], []
    lam_kind = lam_par = None
    for l in fp.LIFTS:
        cell = _C4_CACHE[f"{sk}_{l}"]
        fit = cell["main"] if scenario == "main" else cell["sens"][scenario]
        beta.append(float(fit["coef"]["ltm"] + fit["coef"]["ltmZ"] * (age - 40.0) / 10.0))
        c.append(float(fit["c_best"]))
        d0.append(float(fit["coef"]["t"]))
    kind = {"main": ("lin30", 1.0), "S1_step30": ("step30", 1.0), "S2_lin40": ("lin40", 1.0), "size_x0.5": ("lin30", 0.5), "size_x1.5": ("lin30", 1.5)}[scenario]
    # lambda is per lift in the source (Hughes rate by muscle group); ModelR holds one rate per lift through lam_par vectors
    pars = []
    for l in fp.LIFTS:
        sh = lb.Shape(kind[0], _C4_CACHE[f"{sk}_{l}"]["lambda_H"], kind[1])
        pars.append(sh.size * (sh.k if kind[0] != "step30" else sh.lam_h))
    if variant == "E":                                           # A2: one A, k for all lifts, sexes and ages (M0), from the A2 fit only
        th = json.load(open(A2_JSON, encoding="utf-8"))["forms"]["E"]["theta"]
        A_, k_ = math.exp(th["ln_A"]), math.exp(th["ln_k"])
        info = dict(c4_scenario=scenario, c4_variant="E", growth_A=A_, growth_k=k_, c4_lam_kind=kind[0], c4_lam_par=pars)
        return dict(c4="E", age0=float(age), lam_kind=kind[0], lam_par=pars, growth_A=A_, growth_k=k_), info
    info = dict(c4_scenario=scenario, c4_variant=variant, beta_tr=beta, delta0=d0, c4_c_fit=c, c4_lam_kind=kind[0], c4_lam_par=pars)
    if min(beta) <= 0:
        info["failure"] = "c4: beta_tr <= 0"
    kw = dict(beta=beta, c4=variant, age0=float(age), lam_kind=kind[0], lam_par=pars)
    if variant == "O":
        kw.update(c=c, delta0=d0)
    return kw, info
