"""FG-RESET-001: the single minimal reference path (docs/fg_reset_001_prereg.md).

    initial joint distribution C_i (existing generator, unchanged)
      -> actual behaviour U_it ~ pi(. | C_i, H_it-, I_it, G_it, E_it)       (this module)
      -> physiology transition X' = F_theta(t, X, U; C)                    (fg_reset_physio)
      -> FitGraph observation / Analytics (recorded events only)           (ObservedStore, Insight)
      -> next behaviour

Behaviour (report eqs 15-16):
    u^0 ~ pi_0(. | h, E)                   existing base_plan + exogenous within-person variation (intake, sleep, caffeine, execution)
    u^A = pi_A(u^0, a_t; psi_A)            existing self reaction (sessions below n0, sleep < 6.5 h), probability psi_A; same in A and B
    D   ~ Cat(accept, modify, reject; psi_G)                 per Guidance item (world B only)
    u   = (1 - J_D) u^A + J_D g,  J_reject = 0           executed behaviour; counts by randomised rounding (existing K)
Removed from the reference path (kept in Git): 'later' / 'no_response', habituation, carry-over, effective kernels, app-logging
dropout, partial logging, decay, the sleep-short execution penalty, caffeine -> sleep, sleep -> intake / execution / partition,
protein -> accretion, load / RIR weights, SMM -> strength, the evaluation-only standardised test.

Unidentified parameters are symbols (None). `run_gate` refuses a run while any is None; code tests pass a labelled technical
fixture (`fixture_label`), and everything they produce carries that label: those outputs are not results.
Analytics and Guidance here are mocks (`mock_test_only`), never Guidance effects.

FG-RESET-001-R1 (docs/fg_reset_001_r1_prereg.md):
  intake     EI_t = E_u (1 + gap) exp(e_t - s_w^2/2) (1 + energy_rel), E_u = usual macro energy from the generator's N1
             model (normal-conditional split, Seoul VR); Hall EI_b = E_u (1 + gap) (A-H1); no PAL x RMR intake, no AR term
  dose       strength g_j = wbar_L,j f_s(V_j)/f_s(V_ref) (load categories); SMM g_M = f_RIR(RIRbar) f_h(V_M)/f_h(V_B);
             H x f_P(protein 7-day mean g/kg)
  decisions  D and J_D change the plan (`plan_changed`); execution is evaluated afterwards from the recorded events
  outcome    primary e1RM_j = Epley of recorded eligible direct sets (status ok / not_performed / not_evaluable); S_j latent
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import observation_model as om  # noqa: E402
import p3_005_params as pp  # noqa: E402
import p3_006_paths as px  # noqa: E402
import strength_eval as se  # noqa: E402
import system_v3 as s3  # noqa: E402  (OPL person mapping only)
from energy_baseline import faucon_ecf, FAUCON_M6  # noqa: E402
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal, body_weight  # noqa: E402,F401
from fgm.contracts import DAYS, SESSION_H, SCHEMA, R2_LABEL  # noqa: E402,F401  (R6-M: constants in the contract layer)
from fgm.gates import run_gate, gate_common, gate_for_world  # noqa: E402,F401
from fgm.m04_guidance import D_CATS  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPL = os.path.join(ROOT, "results", "p3_003", "opl_mixed_model.json")
SMM_SHAPE = os.path.join(ROOT, "calibration", "fg_reset_smm_shape.json")
R2_EST = os.path.join(ROOT, "calibration", "fg_r2_estimates.json")
R3_EST = os.path.join(ROOT, "calibration", "fg_r3_estimates.json")
R4_EST = os.path.join(ROOT, "calibration", "fg_r4_estimates.json")
R5_EST = os.path.join(ROOT, "calibration", "fg_r5_estimates.json")
R5R_EST = os.path.join(ROOT, "calibration", "fg_r5r_estimates.json")
R5_LABEL = "literature_synthesis_model_R5 (comparison-group synthesis; estimated / transferred / calibrated parameters; not FitGraph user evidence)"
R5R_LABEL = "literature_synthesis_model_R5r (Notion R5 text: study-condition joint GLS; estimated / indirect / transferred parameters; not FitGraph user evidence)"
S1_EST = os.path.join(ROOT, "calibration", "fg_s1_estimates.json")
S1_LABEL = "literature_synthesis_model_S1 (pre-main step 1: Theobald plan revision, CALERIE shape x SMART/SMARTER size of J_E(t); estimated / transferred parameters; not FitGraph user evidence)"
S2_EST = os.path.join(ROOT, "calibration", "fg_s2_estimates.json")
S2_LABEL = "literature_synthesis_model_S2 (pre-main step 2: S1 + detraining on existing strength / SMM states; SMM shape and strength scale kept; estimated / transferred parameters; not FitGraph user evidence)"
MONTH_D = 30.4375


def month_of_week(week: int) -> float:
    """S1-5(c): time of week w in months (week midpoint)."""
    return (week + 0.5) * 7.0 / MONTH_D


def integral_mean(a: float, b: float, J0: float, J_inf: float, tau: float) -> float:
    """S1-5(a): mean of J(t) = J_inf + (J0 - J_inf) exp(-t / tau) over [a, b] (months)."""
    return J_inf + (J0 - J_inf) * tau * (math.exp(-a / tau) - math.exp(-b / tau)) / (b - a)


def shape_s(t: float, r_inf: float, tau: float) -> float:
    """S1-5(a): s(t) = J(t) / J_bar(0-6) with J0 = 1 (the shape depends on r_inf = J_inf / J0 and tau only)."""
    return (r_inf + (1 - r_inf) * math.exp(-t / tau)) / integral_mean(0.0, 6.0, 1.0, r_inf, tau)
R4_LABEL = "literature_synthesis_model_R4 (estimated / transferred / calibrated parameters; not FitGraph user evidence)"
R3_LABEL = "literature_synthesis_model_R3 (estimated / transferred / calibrated parameters; not FitGraph user evidence)"
P4_BEH = os.path.join(ROOT, "calibration", "p4_005_behaviour.json")

# pi_0 constants of the existing behaviour code without a source (L3), R1 classification (prereg section 2):
#   needed symbols (they generate fixed behaviour variables): exercise selection, RIR target, caffeine day-to-day SD
#   record-only settings (no outcome effect): bedtime clock, meal count / clock times
#   removed: intake AR rho (no serial term in the variance split)
PI0_L3 = ("p_do_lift", "accessory_share_0.45", "rir_target", "caffeine_day_sd")
RECORD_SETTINGS = ("bedtime_uniform_23_24.5", "meal_n_3_or_4", "meal_clock_times")


OBA_D = (0.275 + 0.448, 0.102, 0.175)        # Oba 2025 JMIR Form Res: accept + later, other activity (modify), remainder
OBA_D_LATER_REJECT = (0.275, 0.102, 0.448 + 0.175)   # R3-5 scenario: 'later' counted as reject


@dataclass
class BehaviourR:
    psi_A: float | None = None
    p_accept: float | None = None
    p_modify: float | None = None            # p_reject = 1 - p_accept - p_modify
    J_accept: float | None = None
    J_modify: float | None = None
    pi0_L3_accepted: bool = False            # True only with a fixture label
    fixture_label: str | None = None
    # ---- R2 (prereg E5): the identified quantity per Guidance domain is E[J] = p_a J_a + p_m J_m = J_eff.
    #   J_eff_domain: domain -> J_eff, or None for a domain without evidence (its effect is withheld: J = 0, D = 'withheld')
    #   decomposition: 'oba' (reference), 'all_accept', 'all_or_none' (bounds); every one keeps E[J] = J_eff
    #   pi0: estimated pi_0 constants (p_do_lift, accessory_share, rir_target, caffeine_day_sd)
    J_eff_domain: dict | None = None
    decomposition: str = "oba"
    pi0: dict | None = None
    status: dict = field(default_factory=dict)
    # ---- R3 (prereg R3-1, R3-5, R3-7): pi_A trigger rule, protein energy coupling, 'later' handling
    pi_A_rule: str = "deficit"                 # 'deficit' (R2) | 'any' (R3) | 'discrepancy' (R4: own planned frequency)
    protein_energy: str = "isocaloric"         # default for protein items WITHOUT a stated energy condition (R4); R2 'isocaloric', R3 'additive'
    psi_A_sleep: float | None = None           # R4: sleep self-reaction probability; None = psi_A (R2/R3 transfer); 0 = withheld
    decomposition_domain: dict = field(default_factory=dict)   # R4: domain -> decomposition (protein: all_or_none from PROMISS)
    honour_item_energy: bool = True            # R4 fix; False reproduces the R3 error (global protein_energy for every item)
    iso_compensation: float = 1.0              # R5: share c of the added protein energy offset by lower C + F under an isocaloric
                                               #     item (1 = exact isocaloric, R4; PROMISS estimate in r5_reference)
    pi_A_coast: bool = True                    # R5 scenario switch for the 'above own plan' branch of pi_A
    theta_up: float = 0.0                      # S1: plan revision after success (rule 'revision'; Theobald 2025)
    theta_down: float = 0.0                    # S1: plan revision after failure, times min(1, |shortfall|)
    J_time: dict = field(default_factory=dict)  # S1: domain -> dict(kappa, r_inf, tau_m): J_eff(week) = kappa s(t_w) replaces J_eff_domain
    model_label: str | None = None
    # ---- R6-C (docs/fg_reset_001_r6c_prereg.md): integration fixes; False reproduces S2 and every earlier reference bit for bit
    c1_load_once: bool = False                 # C1: Guidance load computed once per exercise and week, before the ACSM self rule
    c2_protein_current_bw: bool = False        # C2: g/kg protein target and its evaluation in the recorded weight at the decision
    c3_initial_constraint: bool = False        # C3: p_exec | n0 on [n0/7, 1]; PAL_total | E_ex,ref on the feasible region

    def J_eff_at(self, domain: str, week: int | None = None):
        """J_eff of a domain; S1 time-dependent form J_eff(w) = kappa * s(t_w), s(t) = (r_inf + (1 - r_inf) e^{-t/tau}) / s_bar(0-6),
        t_w = (w + 0.5) 7 / 30.4375 months, clipped to [0, 1]."""
        if domain in self.J_time and week is not None:
            g = self.J_time[domain]
            return float(min(1.0, max(0.0, g["kappa"] * shape_s(month_of_week(week), g["r_inf"], g["tau_m"]))))
        return self.J_eff_domain.get(domain)

    def missing(self) -> list[str]:
        if self.J_eff_domain is not None:                      # R2 form
            m = [] if self.psi_A is not None else ["psi_A"]
            if self.pi0 is None:
                m += [f"pi0:{k}" for k in PI0_L3]
            return m + [k for k, v in self.status.items() if v == "none" and k not in self.withheld()]
        m = [k for k in ("psi_A", "p_accept", "p_modify", "J_accept", "J_modify") if getattr(self, k) is None]
        if not self.pi0_L3_accepted:
            m += [f"pi0:{k}" for k in PI0_L3]
        return m

    def withheld(self) -> list[str]:
        return [f"J_eff:{d}" for d, v in (self.J_eff_domain or {}).items() if v is None]

    def kernel(self, domain: str, week: int | None = None) -> tuple[np.ndarray, float]:
        """R2: (p_accept, p_modify, p_reject), J for accept and modify, with p_a J + p_m J = J_eff (S1: J_eff of the week)."""
        J_eff = self.J_eff_at(domain, week)
        if J_eff is None:
            return None, 0.0
        dec = self.decomposition_domain.get(domain, self.decomposition)
        if dec == "all_accept":
            return np.array([1.0, 0.0, 0.0]), J_eff
        if dec == "all_or_none":
            return np.array([J_eff, 0.0, 1.0 - J_eff]), 1.0
        pa, pm, pr = OBA_D_LATER_REJECT if dec == "oba_later_reject" else OBA_D   # Oba 2025
        J = J_eff / (pa + pm)
        if J > 1.0:                                            # infeasible with Oba's reject share: J = 1, p_r = 1 - J_eff
            return np.array([J_eff * pa / (pa + pm), J_eff * pm / (pa + pm), 1.0 - J_eff]), 1.0
        return np.array([pa, pm, pr]), J

    def probs(self) -> np.ndarray:
        p = np.array([self.p_accept, self.p_modify, 1.0 - self.p_accept - self.p_modify], float)
        if np.any(p < 0) or abs(p.sum() - 1.0) > 1e-12:
            raise ValueError("psi_G must be a probability vector")
        return p

    def J_of(self, D: str) -> float:
        J = {"accept": self.J_accept, "modify": self.J_modify, "reject": 0.0}[D]
        if not 0.0 <= J <= 1.0:
            raise ValueError("J outside [0, 1]")
        return J


def symbols_from_calibration(fixture: dict | None = None) -> fp.Symbols:
    """Reference symbols: the SMM shape and level from R2 if it passed; the other symbols stay None."""
    sym = fp.Symbols()
    if os.path.exists(SMM_SHAPE):
        r = json.load(open(SMM_SHAPE))
        if r.get("selected"):
            s = r["results"][r["selected"]]
            sym.smm_shape, sym.smm_shape_par, sym.k_M = r["selected"], float(s["par_hat"]), float(s["k_M"])
    for k, v in (fixture or {}).items():
        setattr(sym, k, v)
    return sym


def r2_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """R2 reference parameters with their status classes (calibration/fg_r2_estimates.json; prereg sections 1-2).
    `over` sets sensitivity values (e.g. c_S=..., k_M=..., decomposition=..., J_eff_domain=...)."""
    est = json.load(open(R2_EST))
    ref = est["reference"]
    beh7 = json.load(open(P4_BEH))
    sym = fp.Symbols(form="r2", c_S=ref["c_S"]["value"], smm_shape=ref["smm_shape"]["value"], smm_shape_par=ref["c_M"]["value"],
                     k_M=ref["kappa"]["value"], P_B=ref["P_cal"]["value"], alpha_P=ref["alpha_P"]["value"],
                     status=dict(c_S="calibrated", smm_shape="fitted", c_M="fitted", kappa="calibrated", P_cal="transfer", alpha_P="calibrated"))
    J_s = float(beh7["B1_sessions"]["J_eff"])
    jd = dict(sessions=J_s, sets=J_s, load=J_s, sleep=float(beh7["B6"]["sleep"]["J_eff"]), caffeine=float(beh7["B6"]["caffeine"]["J_eff"]), energy=None)
    sel = est["pi0"]["exercise_selection"]
    pi0 = dict(p_do_lift=tuple(sel["p_do_lift"]), accessory_share=sel["accessory_share"], rir_target=est["pi0"]["rir_target"]["value"],
               caffeine_day_sd=0.0)
    beh = BehaviourR(psi_A=float(beh7["B4_psiA"]["psi_A"]), J_eff_domain=jd, decomposition="oba", pi0=pi0,
                     status=dict(psi_A="transfer", **{f"J_eff:{d}": ("none" if v is None else "transfer") for d, v in jd.items()},
                                 p_do_lift="calibrated", accessory_share="calibrated", rir_target="transfer", caffeine_day_sd="removed"))
    for k, v in over.items():
        if k in ("p_do_lift", "accessory_share", "rir_target"):
            beh.pi0 = dict(beh.pi0, **{k: v})
        elif hasattr(sym, k) and k not in ("status",):
            setattr(sym, k, v)
        else:
            setattr(beh, k, v)
    for d, v in beh.J_eff_domain.items():          # an overridden J_eff is a labelled scenario, never a reference estimate
        if v is None:
            beh.status[f"J_eff:{d}"] = "none"
        elif jd.get(d) != v:
            beh.status[f"J_eff:{d}"] = "scenario"
    return sym, beh


def r3_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """R3 reference (calibration/fg_r3_estimates.json; docs/fg_reset_001_r3_prereg.md). R2 values are kept where R3 did not
    re-estimate them. `over` as in r2_reference, plus pi_A_rule, protein_energy, session_inclusion."""
    sym, beh = r2_reference()
    r3 = json.load(open(R3_EST))
    sym.alpha_P = float(r3["alpha_P"]["reference"]["alpha"])
    sym.status["alpha_P"] = "calibrated (full ODE, Morton)"
    J_s = float(r3["J_sessions"]["J"])
    jd = dict(sessions=J_s, sets=J_s, load=J_s, sleep=float(r3["J_sleep"]["J"]), caffeine=float(r3["J_caffeine"]["J"]),
              energy=float(r3["J_energy"]["J"]), protein=float(r3["J_protein"]["J"]))
    sel = r3["selection"]
    beh.J_eff_domain = jd
    beh.psi_A = float(r3["psi_A"]["R3_rule"]["psi"])
    beh.pi_A_rule = "any"
    beh.protein_energy = "additive"
    beh.pi0 = dict(beh.pi0, p_do_lift=tuple(sel["p_do_lift"]), accessory_share=sel["accessory_share"], session_inclusion=sel["session_inclusion"])
    beh.status = dict(beh.status, psi_A="calibrated (MC, Krukowski + Suzuki)", **{"J_eff:sessions": "transfer (Gavanda, re-read)",
                      "J_eff:sets": "transfer (sessions -> content)", "J_eff:load": "transfer (sessions -> content)", "J_eff:sleep": "transfer",
                      "J_eff:caffeine": "transfer (upper bound)", "J_eff:energy": "calibrated (CALERIE)", "J_eff:protein": "transfer (PROMISS)"},
                      p_do_lift="transfer (GymStreak user shares)", accessory_share="calibrated", session_inclusion="calibrated",
                      protein_energy="transfer (PROMISS)")
    beh.model_label = R3_LABEL
    ref_jd = dict(jd)
    for k, v in over.items():
        if k in ("p_do_lift", "accessory_share", "rir_target", "session_inclusion"):
            beh.pi0 = dict(beh.pi0, **{k: v})
        elif k == "J_eff_domain":
            beh.J_eff_domain = dict(jd, **v)
        elif hasattr(sym, k) and k not in ("status",):
            setattr(sym, k, v)
        else:
            setattr(beh, k, v)
    for d, v in beh.J_eff_domain.items():
        if v is None:
            beh.status[f"J_eff:{d}"] = "none"
        elif ref_jd.get(d) != v:
            beh.status[f"J_eff:{d}"] = "scenario"
    return sym, beh


def r4_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """R4 reference (calibration/fg_r4_estimates.json; docs/fg_reset_001_r4_prereg.md). R3 values kept where R4 did not touch
    them. Changes: pi_A rule 'discrepancy' + refitted psi_A; sleep self-reaction withheld (no evidence; R3 transfer = scenario);
    J_P from PROMISS mean + reach with the protein decomposition all_or_none. Energy conditions of items are honoured in the
    engine (not a parameter). `over` as in r3_reference, plus psi_A_sleep and decomposition_domain."""
    sym, beh = r3_reference()
    r4 = json.load(open(R4_EST))
    beh.psi_A = float(r4["psi_A"]["fit"]["psi_reference"])
    beh.pi_A_rule = "discrepancy"
    beh.psi_A_sleep = 0.0
    J_s = beh.J_eff_domain["sessions"]
    jd = dict(beh.J_eff_domain, protein=float(r4["J_protein"]["J_P"]), reps=J_s, exercise=J_s)
    beh.J_eff_domain = dict(jd)
    beh.decomposition_domain = {"protein": r4["J_protein"]["reference"]["decomposition"]}
    beh.status = dict(beh.status, psi_A=("calibrated (MC, Krukowski + Suzuki; R4 discrepancy rule)" if r4["psi_A"]["fit"]["reproducible"]
                                                             else "boundary (constrained LS; observed Delta N not reproducible under the R4 rule)"), psi_A_sleep="none (withheld)",
                      **{"J_eff:protein": "calibrated (PROMISS mean + reach; all_or_none)",
                         "J_eff:reps": "transfer (sessions -> content; Gavanda program = exercises, sets, reps)",
                         "J_eff:exercise": "transfer (sessions -> content; Gavanda program = exercises, sets, reps)"}, protein_energy="default for items without a condition (PROMISS)")
    beh.model_label = R4_LABEL
    for k, v in over.items():
        if k in ("p_do_lift", "accessory_share", "rir_target", "session_inclusion"):
            beh.pi0 = dict(beh.pi0, **{k: v})
        elif k == "J_eff_domain":
            beh.J_eff_domain = dict(jd, **v)
        elif k == "decomposition_domain":
            beh.decomposition_domain = dict(v)
        elif hasattr(sym, k) and k not in ("status",):
            setattr(sym, k, v)
        else:
            setattr(beh, k, v)
    for d, v in beh.J_eff_domain.items():
        if v is None:
            beh.status[f"J_eff:{d}"] = "none"
        elif jd.get(d) != v:
            beh.status[f"J_eff:{d}"] = "scenario"
    if beh.psi_A_sleep is None or beh.psi_A_sleep > 0:
        beh.status["psi_A_sleep"] = "scenario"
    return sym, beh


def r5_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """R5 reference (calibration/fg_r5_estimates.json; docs/fg_reset_001_r5_prereg.md). R4 values kept where R5 did not touch
    them. Changes: pi_A frequency structure S2 ('exec_gap') with psi_A fitted to the pooled tau_A (Krukowski, Suzuki, Van Hoye);
    psi_A_sleep estimated from NITE (boundary 0); executed compensation c of isocaloric protein items from PROMISS.
    `over` as in r4_reference, plus iso_compensation and pi_A_coast."""
    r5 = json.load(open(R5_EST))
    ps = r5["psi_A"]
    base = dict(psi_A=float(ps["psi_A"]), pi_A_rule=ps["selected_rule"], psi_A_sleep=float(r5["sleep"]["psi_A_sleep"]),
                iso_compensation=float(r5["nutrition"]["compensation"]["c"]))
    sym, beh = r4_reference(**dict(base, **over))
    beh.status = dict(beh.status, psi_A=("calibrated (MC; pooled tau_A Krukowski + Suzuki + Van Hoye; R5 exec_gap rule)" if ps["reproducible"]
                                         else "boundary (constrained LS; maximum inside the tau_A CI, point not reproduced)"),
                      psi_A_sleep="calibrated (NITE Fitbit TST; boundary 0)", iso_compensation="calibrated (PROMISS dE / dP)",
                      J_eff_energy_check="CALERIE kept (SMART self-report, SMARTER no digital increment)")
    for k, v in over.items():
        if k in base and v != base[k]:
            beh.status[k] = "scenario"
    beh.model_label = R5_LABEL
    return sym, beh


def r5r_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """R5 supplementary reference (calibration/fg_r5r_estimates.json; docs/fg_reset_001_r5_prereg_rev.md). On top of r5_reference:
    psi_A from the GLS of the direct resistance-exercise contrasts (Suzuki, Gavanda) under each study's condition; J_sessions from
    the indirect G contrasts (Vetrovsky, SMARTER; SMD transfer) given psi_A, applied to sessions and, as the R4 transfer, to sets /
    load / reps / exercise (J_content); J_E from the joint GLS of CALERIE periods and the SMART PDA+FB arm.
    `over` as in r5_reference, plus J_content (content domains)."""
    r = json.load(open(R5R_EST))
    Js = float(r["J_sessions"]["J_sessions"])
    Jc = float(over.pop("J_content", Js))
    jd = dict(sessions=Js, sets=Jc, load=Jc, reps=Jc, exercise=Jc, energy=float(r["nutrition"]["J_E"]["value"]))
    jd.update(over.pop("J_eff_domain", {}))
    sym, beh = r5_reference(**dict(dict(psi_A=float(r["psi_A"]["psi_A"])), **over))
    base = dict(beh.J_eff_domain)
    beh.J_eff_domain = dict(base, **jd)
    beh.status = dict(beh.status, psi_A="calibrated (GLS of direct contrasts Suzuki + Gavanda under study conditions)",
                      **{"J_eff:sessions": "indirect (Vetrovsky + SMARTER G contrasts, SMD transfer, dose = engine item)",
                         "J_eff:energy": "calibrated (joint GLS CALERIE periods + SMART PDA+FB arm)"},
                      **{f"J_eff:{d}": ("transfer (J_content = J_sessions)" if Jc == Js else "scenario") for d in ("sets", "load", "reps", "exercise")})
    beh.model_label = R5R_LABEL
    return sym, beh


def s1_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """Pre-main step 1 reference (calibration/fg_s1_estimates.json; docs/fg_reset_001_s1_prereg.md). On top of r5r_reference:
    pi_A rule 'revision' (Theobald plan revision of the planned frequency + effort response psi_A, no coasting) with
    (psi_A, theta_up, theta_down) from the direct RT contrasts under the pre-registered constraint; energy Guidance
    J_eff(w) = kappa s(t_w) (CALERIE shape x SMART / SMARTER size). J_sessions, J_content kept from R5r.
    `over` as in r5r_reference, plus theta_up, theta_down, J_time (dict domain -> dict(kappa, r_inf, tau_m); {} = R5r constant)."""
    r = json.load(open(S1_EST))
    rv, en = r["revision"]["reference"], r["energy"]["reference"]
    Jt = over.pop("J_time", dict(energy=dict(kappa=float(en["kappa"]), r_inf=float(en["r_inf"]), tau_m=float(en["tau_m"]))))
    Jt = {d: g for d, g in Jt.items() if d not in over.get("J_eff_domain", {})}   # an explicit constant J_eff override wins (null / range runs)
    base = dict(psi_A=float(rv["psi_A"]), pi_A_rule="revision", theta_up=float(rv["theta_up"]), theta_down=float(rv["theta_down"]), pi_A_coast=False)
    sym, beh = r5r_reference(**dict(base, **over))
    beh.J_time = dict(Jt)
    if "energy" in Jt:          # the constant slot holds the 0-6 month mean (= kappa) for checks that read J_eff without a week
        beh.J_eff_domain = dict(beh.J_eff_domain, energy=float(Jt["energy"]["kappa"]))
    beh.status = dict(beh.status, pi_A_rule="S1 revision (Theobald 2025 structure)",
                      psi_A="calibrated (direct RT contrasts, S1 revision rule, pre-registered constraint)",
                      theta_up="calibrated (direct RT contrasts; " + r["revision"]["rule_applied"] + ")",
                      theta_down="constraint (" + r["revision"]["rule_applied"] + ")",
                      **{"J_eff:energy": "S1: kappa s(t) (CALERIE Dorling 2020 shape; SMART + SMARTER size of the Guidance increment)"})
    for k, v in over.items():
        if k in base and v != base[k]:
            beh.status[k] = "scenario"
    if Jt.get("energy", {}).get("kappa") != float(en["kappa"]) and "energy" not in over.get("J_eff_domain", {}):
        beh.status["J_eff:energy"] = "scenario"
    beh.model_label = S1_LABEL
    return sym, beh


def s2_reference(**over) -> tuple[fp.Symbols, BehaviourR]:
    """Pre-main step 2 reference (calibration/fg_s2_estimates.json; docs/fg_reset_001_s2_prereg.md). On top of s1_reference:
    detraining tau_S (Encarnacao 2022) and tau_M (Grgic 2022) on the existing strength / SMM states; c_M and the OPL strength
    scale are unchanged. `over` as in s1_reference, plus tau_S, tau_M (None = no decay), beta_scale, c_S, smm_shape_par, k_M,
    alpha_P (scenarios)."""
    r = json.load(open(S2_EST))
    dt = r["detraining"]
    base = dict(tau_S=float(dt["tau_S"]["reference"]), tau_M=float(dt["tau_M"]["reference"]))
    phys = ("tau_S", "tau_M", "beta_scale", "c_S", "smm_shape_par", "k_M", "alpha_P")
    po = {k: over.pop(k) for k in list(over) if k in phys}
    sym, beh = s1_reference(**over)
    ref_vals = dict(base, beta_scale=1.0, c_S=sym.c_S, smm_shape_par=sym.smm_shape_par, k_M=sym.k_M, alpha_P=sym.alpha_P)
    for k, v in dict(base, **po).items():
        setattr(sym, k, v)
    sym.status = dict(sym.status, tau_S="transfer (" + dt["tau_S"]["status"] + ")", tau_M="transfer (" + dt["tau_M"]["status"] + ")",
                      beta_scale="reference (OPL)")
    for k, v in po.items():
        if v != ref_vals.get(k):
            sym.status[k] = "scenario"
    beh.model_label = S2_LABEL
    return sym, beh


R6C_LABEL = "R6-C reference: S2 + C1 (Guidance load once) + C2 (protein in recorded weight) + C3 (feasible initial frequency / PAL)"


def r6c_reference(c1: bool = True, c2: bool = True, c3: bool = True, **over) -> tuple[fp.Symbols, BehaviourR]:
    """R6-C reference (docs/fg_reset_001_r6c_prereg.md): s2_reference with the three confirmed integration fixes. Each fix
    can be switched off alone (per-switch decomposition); all off = S2 bit for bit except the model label."""
    sym, beh = s2_reference(**over)
    beh.c1_load_once, beh.c2_protein_current_bw, beh.c3_initial_constraint = c1, c2, c3
    beh.status = dict(beh.status, c1_load_once=str(c1), c2_protein_current_bw=str(c2), c3_initial_constraint=str(c3))
    beh.model_label = R6C_LABEL
    return sym, beh


R6C4_LABEL = "R6-C4 reference: R6-C + C4 strength law (beta_tr(age) from OPL given the external Hughes lambda, minus lambda(age))"
R6C4E_LABEL = "R6-C4E reference: R6-C + A2 strength law f(T) = A(1 - exp(-kT)), G1 stimulus, minus lambda(age)"
C4_SCENARIOS = ("main", "S1_step30", "S2_lin40", "size_x0.5", "size_x1.5")


def r6c4_reference(scenario: str = "main", variant: str = "P", **over) -> tuple[fp.Symbols, BehaviourR]:
    """R6-C + C4 (docs/fg_reset_001_r6c_c4_m07_prereg.md, amendment A1). variant 'P' (main): c_S kept, beta = beta_tr(age),
    minus lambda(age); 'O': the literal pre-registered law (OPL c, delta0, generalised detraining)."""
    if scenario not in C4_SCENARIOS or variant not in ("P", "O", "E"):
        raise ValueError("c4 scenario / variant")
    sym, beh = r6c_reference(**over)
    sym.c4_law, sym.c4_variant = scenario, variant
    sym.status = dict(sym.status, c4_law=f"{scenario} ({variant})", beta="transfer (OPL given Hughes lambda)", lambda_age="transfer (Hughes 2001)")
    beh.model_label = R6C4_LABEL + f" [{scenario}, {variant}]"
    if variant == "E":                                           # A2 adopted law (docs/fg_reset_001_r6c_c4_rct_a2_results.md section 7)
        sym.status = dict(sym.status, beta="not used (E)", growth="estimated (Lyristakis 2026 RCT arms, A2; fails C2, accepted by researcher)")
        beh.model_label = R6C4E_LABEL + f" [{scenario}]"
    return sym, beh


# ------------------------------------------------------------------ R6-M: moved to the module package (re-exported)
# M01 set-up, M02 pi0 parameters, M04 decisions / adherence, M05 execution helpers, M06 dose helpers, M08 records / test,
# M09 controller. Every name callers used is re-exported here; the code itself lives in src/fgm/.
from fgm.m01_population import setup_person, usual_energy, bv_expected_carb_share  # noqa: E402,F401
from fgm.m02_base_behaviour import _bp_v2  # noqa: E402,F401
from fgm.m04_guidance import decide, evaluate_item, _observed, ABS_UNITS  # noqa: E402,F401
from fgm.m05_execution import _shares, _next_load  # noqa: E402,F401
from fgm.m06_physio_input import w_load_from_reps, _NUZZO_MAIN_60, _NUZZO_MAIN_80  # noqa: E402,F401
from fgm.m08_observation import record_e1rm, standard_test, _rows, _direct_ex, TEST_WEEKS, TEST_CV  # noqa: E402,F401
from fgm.m09_controller import simulate_world  # noqa: E402,F401
