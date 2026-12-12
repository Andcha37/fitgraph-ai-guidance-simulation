"""FG-P5-001a: offline 364-day paired engine (A = Analytics only, B = Analytics + Guidance).

Loop per day (time-ordered; decisions read only observations time-stamped before them):
  Mon 00:00  Analytics I from the observation store -> pi_A self plan; world B: Guidance items -> D, J -> U_plan
  Mon 06:30  evaluation-only standardised test in test weeks (0, 13, 26, 39, 52): no exposure, not shown to anyone
  Mon 07:00  weekly BodyMeasurement (BIA-like, measurement error L3)
  day        caffeine events, meals, workout session (sets with loads chosen from observations), sleep at night
  end of day physiology step with the executed inputs (EI, CI, E_ex, g from 7-day fractional sets, g_M)
Analytics and Guidance here are MOCKS for engineering tests (`mock_test_only`); see fitgraph_adapter.py for the
real-service path. Nothing here is a main-experiment estimate.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv
import observation_model as om
import strength_eval as se
import system_v3 as s3
from energy_baseline import faucon_ecf, FAUCON_M6
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal, body_weight
from validity_guard import check_trajectory, check_trajectory_v2
import p3_005_params as pp
import p3_006_paths as px

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPL = os.path.join(ROOT, "results", "p3_003", "opl_mixed_model.json")
LAT = os.path.join(ROOT, "results", "p3_003", "latella_replication.json")
DAYS = 364
SESSION_H = 18.0
EX_OF_LIFT = {"bench": "barbell_bench_press", "squat": "barbell_back_squat", "deadlift": "barbell_deadlift"}


@dataclass
class PhysioConfig:
    strength_structure: str = "opl_log_profiled_c"   # | 'latella_kg_c1'
    mapping: str = "fixed"                           # FG-P3-005: 'fixed' is the conservative baseline; rank_cond /
                                                     # raw_cond are structural sensitivities (D2), never clipped
    V_ref: float = 6.0
    tau_M: float | None = 26.0                       # None -> H = 0 (minimal comparison)
    V_ref_M: float = 10.0
    k_M_source: str = "full_ode"                     # FG-P3-005 (F5): k_M fitted with the full 13-state ODE to total
                                                     # dSMM 1.11 kg at 10.5 weeks | 'integral_H' (legacy, wrong target)
    pal_total: float | None = None                   # None: PAL_total ~ Kim 2017 DLW by sex; a number = sensitivity
    ecf_err_scale: float = 1.0
    energy_start: str = "balance"                    # | 'imbalance' (dEI kJ/d below)
    dEI: float = 0.0
    G0: float = 0.5
    bia: str = "looney_day_test"                     # | 'test_only' | 'legacy'
    pal_source: str = "han2023"                      # FG-P3-006: Han 2023 age x sex | 'kim2017' (legacy)
    pal_trunc: str = "truncnorm"                     # FG-P3-006: inverse-CDF truncation | 'clip' (legacy)
    paths: px.PathConfig = field(default_factory=px.PathConfig)   # FG-P3-006 effect paths E1-E8 (PathConfig.off() = prior)

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


SCHEMA_VERSION = "p5_003.1"
KM_FILE = os.path.join(ROOT, "calibration", "p3_005_kM.json")


def k_M_for(cfg: PhysioConfig) -> float:
    if cfg.k_M_source == "integral_H":
        return s3.k_M_from_target(cfg.tau_M)
    tab = json.load(open(KM_FILE))["k_M_by_tau"]
    key = str(int(cfg.tau_M)) if float(cfg.tau_M).is_integer() else str(cfg.tau_M)
    sc = _p1_scenario(cfg.tau_M)
    if key not in tab and sc is not None:
        return float(sc["k_M"])
    if key not in tab:
        raise KeyError(f"no full-ODE k_M for tau_M={cfg.tau_M}; run p3_005_calibration.py")
    return float(tab[key])


def _p1_scenario(tau_M) -> dict | None:
    """FG-P3-007 P1 tau_M scenario (k_M and alpha_P re-solved at the rounded profile minimum)."""
    try:
        sc = px.load_calibration7().get("P1_scenario")
    except FileNotFoundError:
        return None
    return sc if sc is not None and tau_M is not None and abs(float(tau_M) - sc["tau_M"]) < 1e-9 else None


def alpha_P_for(cal: dict, tau_M) -> float:
    sc = _p1_scenario(tau_M)
    if sc is not None:
        return float(sc["alpha_P"])
    return float(cal["alpha_P_by_tau"][str(int(tau_M))])


def bia_sd(cfg: PhysioConfig) -> dict:
    if cfg.bia == "legacy":
        return dict(W=0.5, SMM=0.8, FM=1.5)
    return dict(pp.BIA_SD_TEST_ONLY if cfg.bia == "test_only" else pp.BIA_SD)


# ------------------------------------------------------------------ composition helpers (F2)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(24)
_GH_W = _GH_W / _GH_W.sum()


def shares_from_alr(aC: float, aP: float) -> tuple[float, float, float]:
    eC, eP = math.exp(aC), math.exp(aP)
    qF = 1.0 / (1.0 + eC + eP)
    return eC * qF, eP * qF, qF


def expected_carb_share(tr) -> float:
    """E[qC] over the within-person alr noise (Gauss-Hermite), so CI_b matches the mean daily carbohydrate."""
    aC0 = math.log(tr.carb_share / tr.fat_share)
    aP0 = math.log(tr.protein_share / tr.fat_share)
    sC, sP = tr.intake_w_sd[1], tr.intake_w_sd[2]
    tot = 0.0
    for x1, w1 in zip(_GH_X, _GH_W):
        for x2, w2 in zip(_GH_X, _GH_W):
            tot += w1 * w2 * shares_from_alr(aC0 + sC * x1, aP0 + sP * x2)[0]
    return float(tot)


def prior_configs() -> tuple[dict, dict]:
    """(physio overrides, behaviour overrides) that reproduce the FG-P5-002 engine (R1 reduction)."""
    return (dict(pal_source="kim2017", pal_trunc="clip", paths=px.PathConfig.off()),
            dict(caffeine_sleep_mode="linear", decay_mode="legacy_fixed", decay_lambda=pp.DECAY_LAMBDA, met_older=False))


def p5_003_configs() -> tuple[dict, dict]:
    """(physio, behaviour) overrides of the FG-P5-003 reference (R1': must reproduce p5_003/new-* bitwise)."""
    return dict(paths=px.PathConfig()), {}


def p5_004_configs() -> tuple[dict, dict]:
    """FG-P3-007 / FG-P4-005 reference (docs/validation_p3_007_prereg.md): physiology estimates + effective behaviour kernels."""
    return dict(paths=px.PathConfig.p5_004()), bv.p5_004_behaviour()


def reference_session(tr, bp: bv.BehaviourParamsV2, crn: bv.CRN):
    """Habitual session (week-0 base plan): sets, minutes (GymStreak min/set) and Compendium code."""
    pb0 = bv.base_plan(tr, 0, crn, bp)
    n_sets = sum(pb0.sets.values())
    sq_dl = sum(v for ex, v in pb0.sets.items() if ex in ("barbell_back_squat", "barbell_deadlift"))
    met, code = pp.session_met(sq_dl, n_sets, bp.met_vigorous)
    return n_sets, n_sets * pp.set_minutes(pp.DEFAULT_REST_S), met, code


# ------------------------------------------------------------------ person setup (identical for A and B)
def setup_person(row: dict, idx: int, cfg: PhysioConfig, bp: bv.BehaviourParamsV2, seed: int, z_rank: dict, opl: dict, lat: dict):
    crn = bv.CRN(seed, idx)
    tr = bv.make_traits(row, crn, bp)
    male = tr.sex == "M"
    BW = float(row["HE_wt"])
    F0 = float(row["FM"])
    info0 = dict(pid=tr.pid, idx=idx, sex=tr.sex, age=tr.age, n0=tr.n0, composition_status=tr.composition_status)
    if tr.composition_status == "composition_missing":
        return None, dict(info0, failure="composition_missing: no usual N1 composition (never filled with a fixed share)")
    ecf_mu = float(faucon_ecf(male, BW, tr.height_cm, tr.age))
    ECF0 = ecf_mu + cfg.ecf_err_scale * FAUCON_M6["bias_iqr_L"] / 1.349 * crn.z("trait", "ecf")
    hp = HallParams()
    rmr = mifflin_rmr_kcal(male, BW, tr.height_cm, tr.age) * KCAL
    if cfg.pal_total is not None:
        pal_tot = float(cfg.pal_total)
    elif cfg.pal_source == "kim2017" and cfg.pal_trunc == "clip":
        pal_tot = pp.pal_total(tr.sex, crn.z("trait", "pal"))             # legacy path (bitwise FG-P5-002)
    else:
        pal_tot = pp.pal_total_v2(tr.sex, tr.age, crn.z("trait", "pal"), cfg.pal_source, cfg.pal_trunc)
    n_sets, mins_ref, met_ref, code_ref = reference_session(tr, bp, crn)
    E_sess_ref = pp.session_energy_kj_age(code_ref, met_ref, BW, mins_ref, tr.age, bp.met_replaced, bp.met_older)
    E_ex_ref = tr.n0 * E_sess_ref / 7.0                                    # habitual (executed) exercise, kJ/d
    # FG-P3-006 (14.3): this is a Hall-effective parameter: delta_base W0 + E_ex,ref = delta_total W0 with the activity term
    # delta W = (1 - beta_TEF) (PAL - 1) RMR - ... ; the physical PAL without structured exercise is PAL_total - E_ex,ref/RMR.
    pal_base = pal_tot - E_ex_ref / ((1.0 - hp.beta_TEF) * rmr)            # = pal_base_hall_eff
    pal_base_phys = pal_tot - E_ex_ref / rmr
    EI_b = pal_tot * rmr
    delta_tot = delta_from_pal(pal_tot, rmr, BW)
    delta_base = delta_from_pal(pal_base, rmr, BW)
    fail = None
    if pal_base < 1.0 / (1.0 - hp.beta_TEF):
        fail = f"PAL_base {pal_base:.3f} implies negative non-exercise activity: habitual exercise energy exceeds PAL_total"
    qC_mean = expected_carb_share(tr) if tr.composition_status == "n1_usual" else tr.carb_share
    try:
        base = make_baseline(F0=F0, G0=cfg.G0, ECF0=ECF0, BW0=BW, EI_b=EI_b, CI_b=qC_mean * EI_b, delta=delta_tot)
    except ValueError as e:
        return None, dict(info0, failure=f"baseline: {e}")
    M0 = row.get("SMM_kg")
    if M0 is None or not np.isfinite(M0):
        M0 = row.get("SMM_est_provisional_kg")
    M0 = float(M0) if M0 is not None else float("nan")
    if not np.isfinite(M0):
        fail = fail or "M0 missing"
    elif M0 >= base.L0:
        fail = fail or f"M0 ({M0:.2f}) >= L0 ({base.L0:.2f}): initial partition conflict, reported, not truncated"
    S0 = np.array([float(row.get(f"latent_e1rm_{l}_kg", float("nan"))) for l in s3.LIFTS])
    if not np.all(np.isfinite(S0)) or np.any(S0 <= 0):
        fail = fail or "latent strength missing"
    sk = "M" if male else "F"
    info = dict(info0, height_cm=tr.height_cm, BW0=BW, F0=F0, ECF0=ECF0, ECF_mu=ecf_mu, L0=base.L0,
                M0=M0, r_M=M0 / base.L0 if np.isfinite(M0) else None, EI_b=EI_b, pal_total=pal_tot, pal_base_hall_eff=pal_base,
                pal_base_physical=pal_base_phys, executed_expected=min(7.0, tr.n_plan_mean) * tr.p_exec,
                E_ex_ref_kJ=E_ex_ref, session_code_ref=code_ref, sets_ref=n_sets, p_exec=tr.p_exec, n_plan_mean=tr.n_plan_mean,
                plan_shortfall=tr.plan_shortfall, carb_share=tr.carb_share, protein_share=tr.protein_share, fat_share=tr.fat_share,
                intake_w_sd_logE=tr.intake_w_sd[0], lifts_done=",".join(tr.lifts_done),
                sleep_mean_h=tr.sleep_mean_h, caffeine_mg=tr.caffeine_mg, S0_bench=S0[0], S0_squat=S0[1], S0_deadlift=S0[2], failure=fail)
    if fail:
        return None, info
    if cfg.strength_structure == "opl_log_profiled_c":
        betas, cs, extra = [], [], {}
        for j, l in enumerate(s3.LIFTS):
            fit = opl[f"{sk}_{l}"]
            r = s3.opl_person_beta(fit, int(row["sex"]), l, tr.age, BW, S0[j], cfg.mapping, z_rank.get(l), crn.z("trait", "u1", l))
            betas.append(r["beta"])
            cs.append(fit["c_best_week"])
            extra[f"resid_z_opl_{l}"] = r["resid_z_opl"]
        strength = s3.StrengthLog(beta=betas, c=cs, V_ref=cfg.V_ref)
        info.update({f"beta_{l}": b for l, b in zip(s3.LIFTS, betas)}, **{f"c_{l}": c for l, c in zip(s3.LIFTS, cs)}, **extra)
    elif cfg.strength_structure == "latella_kg_c1":
        dvmap = {"bench": "Bench", "squat": "Squat", "deadlift": "Deadlift"}
        b = [s3.latella_kg_slope(lat["dv"][dvmap[l]]["c1_fixed"], tr.age, BW, 1.0 if male else 0.0, lat["centring"]) for l in s3.LIFTS]
        strength = s3.StrengthKg(b=b, c=[1.0, 1.0, 1.0], V_ref=cfg.V_ref)
        info.update({f"b_kg_{l}": v for l, v in zip(s3.LIFTS, b)})
    else:
        raise ValueError(cfg.strength_structure)
    smm = s3.SMMParams(tau_M=cfg.tau_M, V_ref_M=cfg.V_ref_M, k_M=k_M_for(cfg)) if cfg.tau_M else None
    model = s3.ModelV3(base=base, strength=strength, smm=smm, r_M=M0 / base.L0)
    a8 = cfg.paths.E8_a
    if a8 != 0.0 and strength.scale == "log":
        # E8: the person's reference M path (g = g_M = 1, habitual intake and exercise energy, protein at P_ref)
        u_ref = dict(EI=EI_b, CI=qC_mean * EI_b, E_ex=E_ex_ref, delta=delta_base)
        if cfg.paths.E8_mref == "habitual" and cfg.paths.E6 and smm is not None:
            # FG-P3-007 P9 (B): reference M path at the person's habitual protein (g/kg) instead of P_ref
            P_hab = tr.protein_share * EI_b / KCAL / 4.0 / BW
            u_ref["fH"] = px.f_protein(P_hab, alpha_P_for(px.load_calibration(), cfg.tau_M))
            info.update(P_hab_g_kg=P_hab, fH_ref=u_ref["fH"])
        elif cfg.paths.E8_mref not in ("p_ref", "habitual"):
            raise ValueError(cfg.paths.E8_mref)
        TMg, Mg = s3.reference_M_path(model, model.x0(S0, M0), u_ref)
        model.strength = s3.StrengthLog(beta=strength.beta, c=strength.c, V_ref=cfg.V_ref, a=a8, b_N=strength.beta, M_ref_T=TMg, M_ref=Mg)
        info.update(E8_a=a8, M_ref_52wk=float(np.interp(52.0, TMg, Mg)))
    info["model_hash"] = s3.model_hash(model)
    info["k_M"] = smm.k_M if smm else 0.0
    # FG-P3-006 habitual reference states for the difference-from-habitual paths
    sd_h = bp.sleep_ar_sd_h
    hab_events = [(h, tr.caffeine_mg / len(tr.caffeine_times_h)) for h in tr.caffeine_times_h] if tr.caffeine_mg > 0 else []
    ref = dict(mu_h=tr.sleep_mean_h, sd_h=sd_h, sd7=sd_h / math.sqrt(7.0), pi_short=px.pi_short(tr.sleep_mean_h, sd_h),
               C_hab=px.c_star(hab_events, SESSION_H, BW))
    if cfg.paths.any_on():
        cal = px.load_calibration()
        ref["alpha_P"] = alpha_P_for(cal, cfg.tau_M) if (cfg.paths.E6 and cfg.tau_M) else 0.0
        if cfg.paths.E4b_xi == "p3_007":
            xi = float(px.load_calibration7()["P7_E4b"]["M1"]["xi"])
        elif cfg.paths.E4b_xi == "p3_006":
            xi = float(cal["xi_s"])
        else:
            raise ValueError(cfg.paths.E4b_xi)
        ref["xi_s"] = xi if cfg.paths.E4_partition else 0.0
    info.update(pi_short=ref["pi_short"], C_star_hab=ref["C_hab"])
    return dict(model=model, traits=tr, S0=S0, M0=M0, BW0=BW, male=male, x0=model.x0(S0, M0), pid=tr.pid,
                delta_base=delta_base, EI_b=EI_b, ref=ref), info


def decay_inputs(day: int, last_exp: dict, S0, lifts_done, bp: bv.BehaviourParamsV2, x) -> dict:
    """Strength decay inputs of one day (used by the engine and by the C6-D cessation fixture)."""
    if bp.decay and bp.decay_mode == "legacy_fixed":
        d = np.zeros(3)
        for j, l in enumerate(s3.LIFTS):
            if day - last_exp[l] >= pp.DECAY_GAP_DAYS and x[s3.I_S][j] > S0[j]:
                d[j] = bp.decay_lambda * x[s3.I_S][j]
        return dict(d=d)
    if bp.decay:
        return dict(lam=np.array([bp.decay_lambda if day - last_exp[l] >= pp.DECAY_GAP_DAYS else 0.0 for l in s3.LIFTS]),
                    S_floor=np.array([S0[j] if (bp.decay_floor == "all" or l not in lifts_done) else 1e-6 for j, l in enumerate(s3.LIFTS)]))
    return dict(d=np.zeros(3))


# ------------------------------------------------------------------ one world
def _iso(t: datetime) -> str:
    return t.isoformat()


def _next_load(last: dict | None, ex: str, meta: dict, plan, tr, bp, BW: float) -> tuple[float | None, str]:
    """Load for the first working set of `ex` today, from RECORDED sets only (never from latent strength)."""
    if meta.get("bodyweight"):
        return None, "bodyweight"
    tgt = plan.reps_target.get(ex, bp.target_reps)
    if last is not None and last.get("weight_kg"):
        w, r, rir = last["weight_kg"], last["reps"], last.get("rir")
        if bp.load_progression == "acsm_rir" and rir is not None:
            extra = rir - bp.rir_target
            if extra >= 1:
                inc = min(0.10, 0.02 * extra)                       # ACSM 2009: 2-10 % when 1-2+ reps above target
                return max(w + 2.5, se.round_plate(w * (1.0 + inc))), "acsm_increase"
            if r < tgt - 2:
                return se.round_plate(w * 0.95), "decrease_missed_reps"
            return w, "keep"
        if bp.load_progression == "rir" and rir is not None:
            extra = rir - bp.rir_target
            return (w * 1.05 if extra >= 4 else (w + 2.5 if extra >= 1 else (w * 0.95 if r < tgt - 2 else w))), "legacy_rir"
        return (w + 2.5 if r >= tgt + 1 else (w * 0.95 if r < tgt - 2 else w)), "legacy_reps"
    if meta["role"] == "direct":
        return se.RAMP_RATIO[(tr.sex, meta["lift"])] * BW * 0.75, "first_exposure_ramp"   # protocol constant (sex, BW)
    return 20.0, "engineering_fixture_non_big_three"


def simulate_world(P: dict, idx: int, world: str, bp: bv.BehaviourParamsV2, cfg: PhysioConfig, seed: int, guidance_on: bool = True,
                   days: int = DAYS, keep_events: bool = False, analytics_fn=None, guidance_fn=None, guidance_week0: bool = False,
                   run_meta: dict | None = None):
    """analytics_fn(world, store, now, week) -> {'evidence': dict} (or raises) and guidance_fn(I, store, now, week, plan_self)
    -> list[items] replace the mock Analytics / Guidance. With analytics_fn the Insight comes ONLY from it (F1: no mock
    fallback; an exception gives status 'error' and no reaction)."""
    crn = bv.CRN(seed, idx)              # same CRN object identity for A and B (keys decide the draws)
    tr, m = P["traits"], P["model"]
    if analytics_fn is not None and guidance_fn is None and world == "B" and guidance_on:
        raise ValueError("real Analytics with mock Guidance would need mock Analytics; give guidance_fn or guidance_on=False")
    a_src = "fitgraph_analytics" if analytics_fn is not None else "mock_test_only"
    g_src = "none" if world == "A" or not guidance_on else ("fitgraph_guidance" if guidance_fn is not None else "mock_test_only")
    prov = dict(run_id=(run_meta or {}).get("run_id"), scenario_id=(run_meta or {}).get("scenario_id"), pid=P.get("pid"), world=world,
                analytics_source=a_src, guidance_source=g_src, schema_version=SCHEMA_VERSION)
    store = bv.ObservedStore()
    x = P["x0"].copy()
    traj = np.zeros((days + 1, s3.N_STATE))
    traj[0] = x
    diag = dict(max_energy_residual=0.0, min_R=float("inf"), failure=None, failure_day=None)
    weekly, events, tests = [], collections.Counter(), []
    ev_rows = [] if keep_events else None
    sets_window = collections.deque(maxlen=7)   # per-day dict: lift -> fractional sets; plus 'total'
    sd_E = tr.intake_w_sd[0]
    a_int = sd_E * crn.z("int", -1)             # stationary start (was 0)
    a_slp = bp.sleep_ar_sd_h * crn.z("slp", -1)
    last_sleep_h = tr.sleep_mean_h
    obs_hist = {l: dict(standard=[], s03=[]) for l in s3.LIFTS}
    n_items_prior = 0
    dec_log = []
    plan_by_day = {}
    I = None
    sd_bia = bia_sd(cfg)
    last_exp = {l: -1 for l in s3.LIFTS}
    S0 = P["S0"]
    aC0 = math.log(tr.carb_share / tr.fat_share) if tr.composition_status == "n1_usual" else None
    aP0 = math.log(tr.protein_share / tr.fat_share) if tr.composition_status == "n1_usual" else None
    n_ev_ref = len(tr.caffeine_times_h)
    f_ref = sum(pp.f_caffeine_min(tr.caffeine_mg / n_ev_ref, tr.bedtime_h - h, bp.caffeine_sleep_mode) for h in tr.caffeine_times_h) \
        if tr.caffeine_mg > 0 and bp.caffeine_sleep_mode != "legacy" else 0.0
    insight_log = []
    PC = cfg.paths
    R = P.get("ref", {})
    nights = collections.deque([tr.sleep_mean_h] * 7, maxlen=7)   # sleep history up to last night (habitual start)
    prot_win = collections.deque(maxlen=7)                         # daily protein g/kg (E6)
    final_week = days // 7                                         # FG-P3-006 (14.3 D5): was hardcoded 52
    trace = collections.defaultdict(float)                         # path trace (weekly sums)

    # FG-P4-005 B5: app logging stops after a Weibull time (same draw in A and B; exercise continues)
    log_stop_day = float("inf")
    if bp.log_dropout_scale_wk > 0:
        log_stop_day = 7.0 * bp.log_dropout_scale_wk * (-math.log(1.0 - crn.u("logstop"))) ** (1.0 / bp.log_dropout_shape)
    n_items_dom = collections.Counter()           # FG-P4-005 B2: prior items per domain (habituation_scope 'domain')
    carry = {}                                    # FG-P4-005 B3: target_var -> (item, J) of the last executed item
    cur_day = [0]

    def rec(table, row, recorded_key):
        events[(table, "true")] += 1
        recorded = crn.u("obs", recorded_key) < bp.log_prob and cur_day[0] < log_stop_day
        if recorded:
            store.add(table, row)
            events[(table, "recorded")] += 1
        if ev_rows is not None:
            ev_rows.append(dict(prov, table=table, recorded=recorded, **{k: (_iso(v) if isinstance(v, datetime) else v) for k, v in row.items()}))
        return recorded

    for day in range(days):
        cur_day[0] = day
        now = bv.T0 + timedelta(days=day)
        wd = day % 7
        week = day // 7
        # ---------------- weekly decisions (Mon 00:00)
        if wd == 0:
            I_mock = None
            if analytics_fn is not None:
                try:
                    out = analytics_fn(world, store, now, week)
                    I = bv.insight_from_evidence((out or {}).get("evidence"))
                except Exception as e:  # recorded, no fallback
                    I = bv.insight_from_evidence(None, error=f"{type(e).__name__}: {e}")
            else:
                I_mock = bv.mock_analytics(store, now, P["BW0"]) if week > 0 else None
                I = bv.insight_from_mock(I_mock)
            if day >= log_stop_day:
                # B5: the person stopped using the app, so no Insight is read (no pi_A reaction, no Guidance). Without
                # this, an empty store reads as zero sessions and drives reactions to missing data (FG-P5-004 v0 flaw).
                I = dict(I, status="app_stopped")
            insight_log.append(dict(week=week, status=I["status"], source=I["source"]))
            pb = bv.base_plan(tr, week, crn, bp)
            ps = bv.self_plan(pb, I, tr, week, crn, bp)
            items, decs = [], []
            if world == "B" and guidance_on and day < log_stop_day and (I["status"] == "valid" or (guidance_week0 and guidance_fn is not None)):
                items = guidance_fn(I, store, now, week, ps) if guidance_fn is not None else bv.mock_guidance(I_mock, tr, week, crn, bp, P["BW0"])
                if bp.habituation_scope == "time_linear":
                    # V9 structure alternative: HeartSteps linear decline of the effect, zero at habituation_zero_day
                    f_t = max(1e-12, 1.0 - 7.0 * week / bp.habituation_zero_day)
                    n_eff = -math.log(f_t) / bp.habituation if bp.habituation > 0 else 0.0
                    decs = [bv.decide(it, n_eff, crn, bp, week) for it in items]
                elif bp.habituation_scope == "domain":
                    decs = []
                    for it in items:
                        decs.append(bv.decide(it, n_items_dom[it["domain"]], crn, bp, week))
                        n_items_dom[it["domain"]] += 1
                else:
                    decs = [bv.decide(it, n_items_prior, crn, bp, week) for it in items]
                n_items_prior += len(items)
                dec_log.extend(dict(prov, week=week, **d, domain=it["domain"], target_var=it["target_var"], direction=it["direction"],
                                    magnitude=it["magnitude"], value=it.get("value"), appropriate=it["appropriate"]) for it, d in zip(items, decs))
            carried = []
            if bp.carry_rho > 0 and world == "B":
                # B3: an executed change persists with weekly retention rho in weeks without a newly executed item on it
                new_exec = {it["target_var"]: (it, dc["J"]) for it, dc in zip(items, decs) if dc["J"] > 0}
                for tv in list(carry):
                    if tv not in new_exec:
                        it0, J0 = carry[tv]
                        Jc = J0 * bp.carry_rho
                        if Jc < 0.01:
                            del carry[tv]
                            continue
                        carry[tv] = (it0, Jc)
                        carried.append((dict(it0, item_id=f"{it0['item_id']}-c{week}"), dict(J=Jc, start_weekday=0, item_id=f"{it0['item_id']}-c{week}")))
                carry.update(new_exec)
            for k in range(7):
                active = [(it, dc) for it, dc in zip(items, decs) if dc["J"] > 0 and dc["start_weekday"] is not None and dc["start_weekday"] <= k] + carried
                plan_by_day[week * 7 + k] = bv.apply_guidance(ps, [a for a, _ in active], [b for _, b in active], tr, crn, week, P["BW0"]) if active else ps
            wk_row = dict(prov, week=week, n_items=len(items), n_executed=sum(d["executes"] for d in decs),
                          J_mean=float(np.mean([d["J"] for d in decs])) if decs else 0.0, planned_days=len(ps.train_days),
                          insight_status=I["status"])
        plan = plan_by_day[day]
        W_now = float(body_weight(x[0], x[1], x[2], x[3]))
        # ---------------- evaluation-only standardised test (not stored as workout, no exposure)
        if wd == 0 and week in (0, 13, 26, 39) and week < final_week:
            for j, l in enumerate(s3.LIFTS):
                t = se.standardized_test(float(x[s3.I_S][j]), tr.z_reps[l], l, obs_hist[l], tr.sex, P["BW0"], day)
                tests.append(dict(prov, week=week, lift=l, latent_S=float(x[s3.I_S][j]), standard_e1RM=t["standard_e1RM"], reason=t["reason"],
                                  ref_source=t["ref_source"]))
                if t["standard_e1RM"] is not None:
                    obs_hist[l]["standard"].append((day, t["standard_e1RM"]))
        # ---------------- body measurement (Mon 07:00; BIA error: Looney 2024 day + test components)
        if wd == 0:
            bm = dict(measured_at=now + timedelta(hours=7), weight_kg=round(W_now + sd_bia["W"] * crn.z("obsE", day, "wt"), 1),
                      skeletal_muscle_kg=round(float(x[s3.I_M]) + sd_bia["SMM"] * crn.z("obsE", day, "smm"), 1),
                      body_fat_kg=round(float(x[0]) + sd_bia["FM"] * crn.z("obsE", day, "fat"), 1), measurement_method="bia")
            rec("BodyMeasurement", bm, (day, "bm"))
        # ---------------- caffeine
        bed = tr.bedtime_h - plan.sleep_shift_min / 60.0
        caf_mg_day, caf_late_mg, f_today = 0.0, 0.0, 0.0
        caf_events = []
        if tr.caffeine_mg > 0:
            tot = tr.caffeine_mg * math.exp(bp.caffeine_day_sd * crn.z("caf", day, "tot") - bp.caffeine_day_sd ** 2 / 2) * (1 + plan.caffeine_rel)
            n_ev = len(tr.caffeine_times_h)
            for k, h in enumerate(tr.caffeine_times_h):
                hh = min(h, plan.caffeine_latest_h - 1.0) if plan.caffeine_latest_h is not None else h
                mg = round(tot / n_ev, 1)
                if not 0 <= mg <= 2000:
                    raise ValueError("caffeine outside FitGraph constraint")
                rec("CaffeineIntake", dict(consumed_at=now + timedelta(hours=hh), kind="coffee", caffeine_mg=mg), (day, "caf", k))
                caf_mg_day += mg
                caf_events.append((hh, mg))
                if hh >= 14:
                    caf_late_mg += mg
                if bp.caffeine_sleep_mode != "legacy":
                    f_today += pp.f_caffeine_min(mg, bed - hh, bp.caffeine_sleep_mode)
        # ---------------- intake and meals (F2: usual N1 composition + within-person noise; energy level from balance)
        if bp.intake_sd_source == "legacy" or aC0 is None:
            a_int = bp.intake_ar_rho * a_int + bp.intake_ar_sd * math.sqrt(1 - bp.intake_ar_rho ** 2) * crn.z("int", day)
            EI_kcal = m.base.EI_b / KCAL * (1.0 + plan.energy_rel + a_int)
            qC, qP, qF = tr.carb_share, tr.protein_share, tr.fat_share
        else:
            a_int = bp.intake_ar_rho * a_int + sd_E * math.sqrt(1 - bp.intake_ar_rho ** 2) * crn.z("int", day)
            EI_kcal = m.base.EI_b / KCAL * math.exp(a_int - sd_E ** 2 / 2.0) * (1.0 + plan.energy_rel)
            qC, qP, qF = shares_from_alr(aC0 + tr.intake_w_sd[1] * crn.z("intC", day), aP0 + tr.intake_w_sd[2] * crn.z("intP", day))
        if cfg.energy_start == "imbalance":
            EI_kcal += cfg.dEI / KCAL
        h7 = float(np.mean(nights))
        dEI_s = px.dEI_sleep_kcal(h7, R["mu_h"], R["sd7"], PC.E4_ei) if PC.E4_ei != "off" else 0.0
        if dEI_s != 0.0:
            EI_kcal += dEI_s                                       # E4a: difference from the habitual expectation
        if EI_kcal <= 0:
            raise ValueError("non-positive intake")
        prot_kcal = qP * EI_kcal
        fat_kcal = qF * EI_kcal
        if plan.protein_mix is not None:
            # protein target: executed protein = (1-J) habitual + J target; the change displaces carbohydrate and fat in
            # the person's usual C:F ratio (day energy unchanged). Executed protein is capped at 35 % of the day's energy
            # (upper bound of the IOM protein AMDR, 10-35 % of energy); capped days are counted.
            J, tgt = plan.protein_mix
            want = (1 - J) * prot_kcal + J * tgt * P["BW0"] * 4.0
            cap = pp.PROTEIN_AMDR_MAX * EI_kcal
            if want > cap:
                diag["protein_capped_days"] = diag.get("protein_capped_days", 0) + 1
            new_p = min(want, cap)
            rest = EI_kcal - new_p
            fat_kcal = rest * qF / (qC + qF)
            prot_kcal = new_p
        carb_kcal = EI_kcal - prot_kcal - fat_kcal
        if carb_kcal <= 0:
            raise ValueError("carbohydrate energy <= 0 after protein target")
        prot_win.append(prot_kcal / 4.0 / W_now)
        shares = np.array([0.25, 0.35, 0.30, 0.10][:tr.meal_n], float)
        shares = shares * np.exp(0.15 * np.array([crn.z("meal", day, k) for k in range(tr.meal_n)]))
        shares = shares / shares.sum()
        hours = [7.5, 12.5, 19.0, 15.5][:tr.meal_n]
        acc = 0.0
        meal_sum = 0.0
        for k in range(tr.meal_n):
            e = round(EI_kcal * shares[k], 1) if k < tr.meal_n - 1 else round(EI_kcal - acc, 1)
            acc += e
            meal_sum += e
            rec("Meal", dict(eaten_at=now + timedelta(hours=hours[k]), energy_kcal=e, carbs_g=round(carb_kcal * e / EI_kcal / 4, 1),
                             protein_g=round(prot_kcal * e / EI_kcal / 4, 1), fat_g=round(fat_kcal * e / EI_kcal / 9, 1), nutrient_source="estimate"), (day, "meal", k))
        diag["meal_sum_err_max"] = max(diag.get("meal_sum_err_max", 0.0), abs(meal_sum - EI_kcal))
        # ---------------- workout (F6: loads from recorded sets; set time includes rest; ended_at recorded)
        V_day = {l: 0.0 for l in s3.LIFTS}
        total_sets = 0
        hyp_sets = 0.0                                             # FG-P3-007 E7_rir: RIR-weighted sets (hypertrophy)
        minutes = 0.0
        sq_dl = 0
        if wd in plan.train_days:
            p_exec = tr.p_exec - (bp.sleep_short_penalty if last_sleep_h < 6.0 else 0.0)
            if PC.E2_amp != 0.0:
                p_exec = px.p_exec_day(p_exec, last_sleep_h, R["mu_h"], PC.E2_amp)
            if PC.E2_liao != 0.0:
                p_exec = px.p_exec_liao(p_exec, float(np.mean(list(nights)[-2:])), R["mu_h"], PC.E2_liao)
            if crn.u("exec", day) < p_exec:
                start = now + timedelta(hours=SESSION_H)
                # E1/E5: available strength of this session (S is never multiplied)
                qs = px.q_sleep(last_sleep_h, R["mu_h"], R["sd_h"], PC.E1) if PC.E1 != "off" else np.zeros(3)
                S_now = x[s3.I_S]
                qc = px.q_caf(px.c_star(caf_events, SESSION_H, W_now), R["C_hab"], float(S_now[0]), PC.E5) if PC.E5 != "off" else np.zeros(3)
                A_now = S_now * np.exp(qs + qc)
                trace["qs"] += float(qs.mean())
                trace["qc"] += float(qc.mean())
                trace["n_sess"] += 1
                tt = start
                set_rows = []
                prev_all = store.query("WorkoutSet", now)
                for ex, nsets in plan.sets.items():
                    meta = bv.ALL_EXERCISES[ex]
                    lift = meta["lift"]
                    prev = [s for s in prev_all if s["exercise"] == ex and s["set_type"] == "working"]
                    w, why = _next_load(prev[-1] if prev else None, ex, meta, plan, tr, bp, P["BW0"])
                    if w is not None:
                        if lift and meta["role"] == "direct" and lift in plan.load_rel:
                            w = w * (1 + plan.load_rel[lift])
                        elif ex in plan.load_rel:
                            w = w * (1 + plan.load_rel[ex])
                        if ex in plan.load_abs:
                            Jl, kg = plan.load_abs[ex]
                            w = (1 - Jl) * w + Jl * kg
                        w = se.round_plate(w)
                    tgt = plan.reps_target.get(ex, bp.target_reps)
                    rest = int(plan.rest_s.get(ex, pp.DEFAULT_REST_S))
                    for k in range(int(nsets)):
                        if meta["role"] == "direct" and w is not None:
                            S = float(A_now[s3.LIFTS.index(lift)])
                            rel = w / S
                            rmax = 99 if rel < 0.15 else om.max_reps(rel, lift, tr.z_reps[lift], crn.z("reps", day, ex, k), 1.0)
                            reps = om.performed_reps(tgt, rmax, bp.rir_target)
                            rir = int(min(20, max(0, rmax - reps)))
                        else:
                            reps, rir = tgt, None                  # no latent capacity for this exercise: RIR not observed
                        tt = tt + timedelta(minutes=pp.set_minutes(rest))
                        row = dict(performed_at=tt, exercise=ex, set_index=k, weight_kg=w, reps=int(reps), set_type="working", rir=rir, rest_seconds=rest)
                        if not ((w is None or 0 < w <= 1000) and 0 <= reps <= 1000 and (rir is None or 0 <= rir <= 20)):
                            raise ValueError("set outside FitGraph constraints")
                        set_rows.append(row)
                        if reps > 0:
                            total_sets += 1
                            if PC.E7_rir:
                                hyp_sets += px.f_rir(rir, PC.rir_ref)
                                trace["frir"] += px.f_rir(rir, PC.rir_ref)
                                trace["n_frir"] += 1
                            if lift:
                                wl = px.w_load(rel) if (PC.E7 and meta["role"] == "direct" and w is not None) else 1.0
                                V_day[lift] += (1.0 if meta["role"] == "direct" else 0.5) * wl
                                if meta["role"] == "direct" and w is not None:
                                    trace["wl"] += wl
                                    trace["n_wl"] += 1
                            if ex in ("barbell_back_squat", "barbell_deadlift"):
                                sq_dl += 1
                        # first exposure: the load of the next set follows the observed RIR (exploration within session)
                        if why == "first_exposure_ramp" and rir is not None and k + 1 < int(nsets):
                            w2, _ = _next_load(row, ex, meta, plan, tr, bp, P["BW0"])
                            w = se.round_plate(w2)
                minutes = (tt - start).total_seconds() / 60.0
                sess_rec = rec("WorkoutSession", dict(started_at=start, ended_at=tt, session_type="resistance"), (day, "sess"))
                for k, row in enumerate(set_rows):
                    if sess_rec:
                        rec("WorkoutSet", row, (day, "set", row["exercise"], row["set_index"]))
                    else:
                        events[("WorkoutSet", "true")] += 1
                # weekly S03 observation for the reference load of the evaluation test
                for l in s3.LIFTS:
                    ss = [s for s in store.query("WorkoutSet", now + timedelta(days=1), now) if bv.ALL_EXERCISES[s["exercise"]]["lift"] == l and bv.ALL_EXERCISES[s["exercise"]]["role"] == "direct"]
                    v = om.weekly_best_e1rm(ss)
                    if v is not None:
                        obs_hist[l]["s03"].append((day, v))
        for l in s3.LIFTS:
            if V_day[l] > 0:
                last_exp[l] = day
        # ---------------- sleep (night of `day`; F7: deviation from the person's habitual-caffeine baseline only)
        a_slp = bp.sleep_ar_rho * a_slp + bp.sleep_ar_sd_h * math.sqrt(1 - bp.sleep_ar_rho ** 2) * crn.z("slp", day)
        a_slp = max(-pp.SLEEP_TRUNC_SD * bp.sleep_ar_sd_h, min(pp.SLEEP_TRUNC_SD * bp.sleep_ar_sd_h, a_slp))
        if bp.caffeine_sleep_mode == "legacy":
            caf_term = -bp.late_caffeine_sleep_h_per_100mg * caf_late_mg / 100.0
        else:
            caf_term = (f_today - f_ref) / 60.0
        dur = tr.sleep_mean_h + a_slp + plan.sleep_shift_min / 60.0 + caf_term
        if dur <= 0.5:
            raise ValueError("sleep duration <= 0.5 h")
        st = now + timedelta(hours=bed)
        en = st + timedelta(hours=dur)
        rec("SleepRecord", dict(sleep_start=st, sleep_end=en, total_sleep_min=round(dur * 60, 1), method="app"), (day, "sleep"))
        last_sleep_h = dur
        nights_prev = list(nights)                                  # history up to last night (used today)
        nights.append(dur)
        # ---------------- physiology step
        sets_window.append(dict(V_day, total=(hyp_sets if PC.E7_rir else total_sets)))
        V7 = np.array([sum(d[l] for d in sets_window) for l in s3.LIFTS])
        g = s3.dose_strength(V7, cfg.V_ref)
        gM = float(s3.dose_smm(sum(d["total"] for d in sets_window) / bv.N_MUSCLE_GROUPS, cfg.V_ref_M)) if m.smm else 0.0
        if minutes > 0:
            met, _code = pp.session_met(sq_dl, total_sets, bp.met_vigorous)
            E_ex = pp.session_energy_kj_age(_code, met, W_now, minutes, tr.age, bp.met_replaced, bp.met_older)
        else:
            E_ex = 0.0
        u = dict(EI=EI_kcal * KCAL, CI=carb_kcal * KCAL, E_ex=E_ex, g=g, gM=gM, delta=P["delta_base"])
        u.update(decay_inputs(day, last_exp, S0, tr.lifts_done, bp, x))
        fH = 1.0
        if PC.E6 and m.smm is not None:
            fH *= px.f_protein(float(np.mean(prot_win)), R["alpha_P"])
        if PC.E3 != "off" and m.smm is not None:
            fH *= px.f_rec(nights_prev, R["mu_h"], R["sd_h"], PC.E3)
        if fH != 1.0:
            u["fH"] = fH
        if PC.E4_partition and R.get("xi_s", 0.0) != 0.0:
            zs = px.z_sleep(float(np.mean(nights_prev)), R["mu_h"])
            if zs > 0:
                u["xi_p"] = R["xi_s"] * zs
        trace["fH"] += fH
        trace["dEI"] += dEI_s
        trace["xi"] += u.get("xi_p", 0.0)
        try:
            x, dg = s3.step_day(m, x, u, day)
        except s3.StateError as e:
            diag["failure"], diag["failure_day"] = str(e), day
            traj = traj[: day + 1]
            break
        diag["max_energy_residual"] = max(diag["max_energy_residual"], abs(dg["energy_residual"]))
        diag["min_R"] = min(diag["min_R"], dg["R"])
        traj[day + 1] = x
        if wd == 6:
            o = s3.outcomes_latent(m, x)
            ns = max(1.0, trace["n_sess"])
            weekly.append(dict(wk_row, **o, sessions=sum(1 for dd in sets_window if dd["total"] > 0), V_bench=V7[0], V_squat=V7[1], V_deadlift=V7[2],
                               g_bench=float(g[0]), gM=gM, EI_kcal=EI_kcal, sleep_h=dur,
                               trace_qs=trace["qs"] / ns, trace_qc=trace["qc"] / ns, trace_wload=trace["wl"] / max(1.0, trace["n_wl"]),
                               trace_fH=trace["fH"] / 7.0, trace_frir=trace["frir"] / max(1.0, trace["n_frir"]),
                               logging_on=bool(day < log_stop_day), trace_dEI_kcal=trace["dEI"] / 7.0, trace_xi=trace["xi"] / 7.0,
                               protein_g_kg_7d=float(np.mean(prot_win))))
            trace.clear()
    # final evaluation (week = days // 7; FG-P3-006: no longer hardcoded 52)
    if diag["failure"] is None:
        for j, l in enumerate(s3.LIFTS):
            t = se.standardized_test(float(x[s3.I_S][j]), tr.z_reps[l], l, obs_hist[l], tr.sex, P["BW0"], days)
            tests.append(dict(prov, week=final_week, lift=l, latent_S=float(x[s3.I_S][j]), standard_e1RM=t["standard_e1RM"], reason=t["reason"], ref_source=t["ref_source"]))
        bm52 = dict(W=float(body_weight(x[0], x[1], x[2], x[3])) + sd_bia["W"] * crn.z("obsE", days, "wt"), SMM=float(x[s3.I_M]) + sd_bia["SMM"] * crn.z("obsE", days, "smm"),
                    FM=float(x[0]) + sd_bia["FM"] * crn.z("obsE", days, "fat"))
    else:
        bm52 = None
    Wt = traj[:, 0] + traj[:, 1] + 3.7 * traj[:, 2] + traj[:, 3]
    gv = check_trajectory_v2(traj[:, 0], traj[:, 1], Wt, traj[:, 3], P["male"], P["traits"].height_cm / 100.0)
    leak = max(((mx - b).total_seconds() for b, mx in store.access_log), default=-1.0)
    return dict(world=world, x_final=x, traj_hash=hashlib.sha256(traj.tobytes()).hexdigest()[:16], weekly=weekly, tests=tests, events=dict(events),
                diag=diag, guard=dict(valid=diag["failure"] is None, warning=gv["warning"], first_warning=gv["first_warning"],
                                      first_warning_day=gv["first_warning_day"], legacy_W=gv["legacy_W"], all=gv["all"],
                                      ecf_rel_min=float(traj[:, 3].min() / traj[0, 3] - 1), ecf_rel_max=float(traj[:, 3].max() / traj[0, 3] - 1)),
                bm52=bm52, final_week=final_week, decisions=dec_log, leak_max_seconds=leak, event_rows=ev_rows, n_obs_rows={k: len(v) for k, v in store.rows.items()},
                insight_log=insight_log, provenance=prov)


# ------------------------------------------------------------------ population and runner
def demo_population(n: int, seed: int) -> pd.DataFrame:
    """Independent artificial humans from the synthetic generator fixture (no KNHANES)."""
    import generate_population_v2 as g2
    import nutrition_joint as nj
    p, sp, cp = g2.demo_params()
    pop, _ = g2.generate_population_v2(p, sp, cp, None, n, seed, nutrition_params=nj.demo_params())
    pop["population_source"] = "synthetic_fixture_demo_params"
    return pop


def residual_ranks(pop: pd.DataFrame, opl: dict) -> list[dict]:
    """Normal scores of each person's OPL-intercept residual within the generated population, per sex and lift."""
    out = [dict() for _ in range(len(pop))]
    for sex, sk in ((1, "M"), (2, "F")):
        ids = np.where(pop.sex.to_numpy() == sex)[0]
        for l in s3.LIFTS:
            fit = opl[f"{sk}_{l}"]
            r = []
            for i in ids:
                row = pop.iloc[i]
                sc, fx = fit["scaling"], fit["fixed"]
                A = (row.age - sc["age_mean"]) / sc["age_2sd"]
                W = (row.HE_wt - sc["bw_mean"]) / sc["bw_2sd"]
                r.append(math.log(row[f"latent_e1rm_{l}_kg"]) - (fx["Intercept"] + fx["A"] * A + fx["W"] * W + fx["A:W"] * A * W))
            rk = pd.Series(r).rank().to_numpy()
            from scipy.special import ndtri
            z = ndtri((rk - 0.5) / len(rk))
            for i, zz in zip(ids, z):
                out[i][l] = float(zz)
    return out


def run_pilot(pop: pd.DataFrame, cfg: PhysioConfig, bp: bv.BehaviourParamsV2, seed: int, tag: str, outdir: str, keep_events: bool = True):
    opl = json.load(open(OPL))["fits"]
    lat = json.load(open(LAT))
    zr = residual_ranks(pop, opl)
    persons, weekly, tests, pairs, diags, decisions, events = [], [], [], [], [], [], []
    t0 = time.time()
    for i in range(len(pop)):
        row = pop.iloc[i].to_dict()
        P, info = setup_person(row, i, cfg, bp, seed, zr[i], opl, lat)
        persons.append(info)
        if P is None:
            diags.append(dict(pid=info["pid"], world="both", failure=info["failure"]))
            continue
        res = {}
        crashed = False
        for wld in ("A", "B"):
            try:
                r = simulate_world(P, i, wld, bp, cfg, seed, keep_events=keep_events, run_meta=dict(run_id=f"{tag}|{seed}", scenario_id=tag))
            except Exception as e:      # counted, not dropped (P1); the pair has no outcome
                diags.append(dict(pid=info["pid"], world=wld, run_id=f"{tag}|{seed}", scenario_id=tag,
                                  failure=f"exception: {type(e).__name__}: {e}"[:300], valid=False))
                crashed = True
                continue
            res[wld] = r
            weekly.extend(r["weekly"])
            tests.extend(r["tests"])
            decisions.extend(r["decisions"])
            g = r["guard"]
            diags.append(dict(r["provenance"], failure=r["diag"]["failure"], failure_day=r["diag"]["failure_day"],
                              max_energy_residual=r["diag"]["max_energy_residual"], min_R=r["diag"]["min_R"], valid=g["valid"],
                              protein_capped_days=r["diag"].get("protein_capped_days", 0),
                              warning=g["warning"], first_warning=g["first_warning"], first_warning_day=g["first_warning_day"],
                              legacy_W_valid=g["legacy_W"]["valid"], legacy_W_cause=g["legacy_W"]["cause"], legacy_W_first_exit_day=g["legacy_W"]["first_exit_day"],
                              leak_max_seconds=r["leak_max_seconds"], traj_hash=r["traj_hash"],
                              insight_statuses=",".join(sorted({x["status"] for x in r["insight_log"]})),
                              **{f"ev_{k[0]}_{k[1]}": v for k, v in r["events"].items()}))
            if keep_events and r["event_rows"]:
                events.extend(r["event_rows"])
        if not crashed:
            pairs.append(pair_outcome(info, P, res))
    tables = dict(persons=pd.DataFrame(persons), weekly=pd.DataFrame(weekly), tests=pd.DataFrame(tests), pair_outcomes=pd.DataFrame(pairs),
                  diagnostics=pd.DataFrame(diags), decisions=pd.DataFrame(decisions))
    if keep_events:
        tables["events"] = pd.DataFrame(events)
    os.makedirs(outdir, exist_ok=True)
    for k, v in tables.items():
        v.to_csv(os.path.join(outdir, f"{k}.csv.gz"), index=False)
    meta = dict(tag=tag, seed=seed, n=len(pop), physio=asdict(cfg), behaviour=asdict(bp), seconds=round(time.time() - t0, 1), schema_version=SCHEMA_VERSION,
                analytics_source="mock_test_only", guidance_source="mock_test_only", population_source=str(pop.get("population_source", pd.Series(["?"])).iloc[0]))
    json.dump(meta, open(os.path.join(outdir, "registry.json"), "w"), indent=2, default=str)
    return tables, meta


Y_NAMES = ("e1RM_bench", "e1RM_squat", "e1RM_deadlift", "W", "SMM", "FM")


def pair_outcome(info: dict, P: dict, res: dict) -> dict:
    out = dict(pid=info["pid"], sex=info["sex"], age=info["age"], BW0=info["BW0"], F0=info["F0"], M0=info["M0"], n0=info["n0"],
               S0_bench=info["S0_bench"], S0_squat=info["S0_squat"], S0_deadlift=info["S0_deadlift"], sleep0=info["sleep_mean_h"], caffeine0=info["caffeine_mg"])
    x0 = P["x0"]
    W0 = float(body_weight(x0[0], x0[1], x0[2], x0[3]))
    base_lat = dict(e1RM_bench=x0[6], e1RM_squat=x0[7], e1RM_deadlift=x0[8], W=W0, SMM=x0[5], FM=x0[0])
    for k, v in base_lat.items():
        out[f"{k}_lat_0"] = float(v)
    for wld in ("A", "B"):
        r = res[wld]
        out[f"valid_{wld}"] = r["diag"]["failure"] is None
        out[f"guard_valid_{wld}"] = r["guard"]["valid"]
        out[f"warning_{wld}"] = r["guard"]["warning"]
        out[f"legacy_W_valid_{wld}"] = r["guard"]["legacy_W"]["valid"]
        if r["diag"]["failure"] is None:
            x = r["x_final"]
            lat = dict(e1RM_bench=x[6], e1RM_squat=x[7], e1RM_deadlift=x[8], W=float(body_weight(x[0], x[1], x[2], x[3])), SMM=x[5], FM=x[0])
            for k, v in lat.items():
                out[f"{k}_lat_{wld}52"] = float(v)
            for k in ("W", "SMM", "FM"):
                out[f"{k}_obs_{wld}52"] = r["bm52"][k]
        std = {t["lift"]: t for t in r["tests"] if t["week"] == r.get("final_week", 52)}
        std0 = {t["lift"]: t for t in r["tests"] if t["week"] == 0}
        for l in s3.LIFTS:
            out[f"e1RM_{l}_std_{wld}52"] = std.get(l, {}).get("standard_e1RM")
            out[f"e1RM_{l}_std_{wld}52_reason"] = std.get(l, {}).get("reason", "run_failed")
            out[f"e1RM_{l}_std_0"] = std0.get(l, {}).get("standard_e1RM")
    return out
