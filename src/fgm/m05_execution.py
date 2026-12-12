"""M05 Behaviour execution K_exec (R6-M).

Input:  the fixed weekly plan, the person (traits, PersonSetup), the current state only where it sets what can be done
        (body weight for caffeine dosing per kg; latent strength x acute sleep / caffeine effect = available strength A for
        reps and RIR), the world's records before today 00:00 (load of the first working set), CRN, ExecState
Output: DayEvents: the day's actual events in recording order (caffeine, meals, session + sets, sleep) and the values the
        next modules need (intake energy and macros, executed sets, session minutes, q / A, sleep)
Code:   the daily generation part of the former simulate_world, moved line by line; `_next_load`, `_shares`
        moved from fg_reset_engine (re-exported there). Weekly plans are not changed here.
"""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np

import behaviour_v2 as bv
import fg_reset_physio as fp
import observation_model as om
import p3_005_params as pp
import p3_006_paths as px
import strength_eval as se
from fgm.contracts import SESSION_H, DayEvents, ExecState


def _shares(aC: float, aP: float):
    eC, eP = math.exp(aC), math.exp(aP)
    qF = 1.0 / (1.0 + eC + eP)
    return eC * qF, eP * qF, qF


def _next_load(last, ex, meta, plan, tr, rir_target, BW):
    """Load of the first working set from RECORDED sets only (existing ACSM 2009 rule; never from latent strength)."""
    if meta.get("bodyweight"):
        return None, "bodyweight"
    tgt = plan.reps_target.get(ex, 8)
    if last is not None and last.get("weight_kg"):
        w, r, rir = last["weight_kg"], last["reps"], last.get("rir")
        if rir is not None:
            extra = rir - rir_target
            if extra >= 1:
                return max(w + 2.5, se.round_plate(w * (1.0 + min(0.10, 0.02 * extra)))), "acsm_increase"
            if r < tgt - 2:
                return se.round_plate(w * 0.95), "decrease_missed_reps"
            return w, "keep"
        return (w + 2.5 if r >= tgt + 1 else (w * 0.95 if r < tgt - 2 else w)), "reps_rule"
    if meta["role"] == "direct":
        return se.RAMP_RATIO[(tr.sex, meta["lift"])] * BW * 0.75, "first_exposure_ramp"
    return 20.0, "first_exposure_non_big_three"


def init_state(tr, bp, crn: bv.CRN) -> ExecState:
    return ExecState(a_slp=bp.sleep_ar_sd_h * crn.z("slp", -1), last_sleep_h=tr.sleep_mean_h)


def execute_day(day: int, now, wd: int, plan: bv.WeekPlan, x: np.ndarray, W_now: float, P: dict, beh, crn: bv.CRN,
                es: ExecState, store: bv.ObservedStore, aC0: float, aP0: float, sd_E: float, bp: bv.BehaviourParamsV2) -> DayEvents:
    tr, R = P["traits"], P["ref"]
    ev = DayEvents()
    # caffeine (habitual template, day-to-day lognormal variation; executed plan changes)
    bed = tr.bedtime_h - plan.sleep_shift_min / 60.0
    caf_events = []
    if tr.caffeine_mg > 0:
        tot = tr.caffeine_mg * math.exp(bp.caffeine_day_sd * crn.z("caf", day, "tot") - bp.caffeine_day_sd ** 2 / 2) * (1 + plan.caffeine_rel)
        for k, h in enumerate(tr.caffeine_times_h):
            hh = min(h, plan.caffeine_latest_h - 1.0) if plan.caffeine_latest_h is not None else h
            mg = round(tot / len(tr.caffeine_times_h), 1)
            if not 0 <= mg <= 2000:
                raise ValueError("caffeine outside FitGraph constraint")
            ev.rows.append(("CaffeineIntake", dict(consumed_at=now + timedelta(hours=hh), kind="coffee", caffeine_mg=mg), (day, "caf", k)))
            caf_events.append((hh, mg))
    # intake (R1): usual recorded energy of the generated person x independent within-person variation x plan change;
    # usual composition + alr noise; recorded gap kept
    EI_kcal = P["E_u_rec"] * math.exp(sd_E * crn.z("int", day) - sd_E ** 2 / 2.0) * (1.0 + plan.energy_rel)
    qC, qP, qF = _shares(aC0 + tr.intake_w_sd[1] * crn.z("intC", day), aP0 + tr.intake_w_sd[2] * crn.z("intP", day))
    Em = EI_kcal / (1.0 + P["gap"])                       # macro energy 4C + 4P + 9F; EI - Em is the recorded gap
    prot, fat = qP * Em, qF * Em
    carb = Em - prot - fat
    nut_rule = None
    if plan.protein_mix is not None:
        J, tgt = plan.protein_mix
        bw_p = plan.protein_bw if plan.protein_bw is not None else P["BW0"]   # R6-C C2: recorded weight at the decision; None = BW0
        # R4: the item's own energy condition; an energy item of the same week sets the energy target the protein moves
        # inside; only an item without a condition takes the default policy (beh.protein_energy)
        nut_rule = "within_energy_target" if plan.energy_item else (plan.protein_energy or f"default:{beh.protein_energy}")
        if not beh.honour_item_energy:              # R3 behaviour (the error), kept only to reproduce R3 and attribute the fix
            nut_rule = f"default:{beh.protein_energy}"
        if nut_rule in ("additive", "default:additive"):   # protein added, C and F unchanged, total energy rises
            cap = pp.PROTEIN_AMDR_MAX * (Em - prot) / (1.0 - pp.PROTEIN_AMDR_MAX)
            mix = (1 - J) * prot + J * tgt * bw_p * 4.0
            new_p = max(prot, min(mix, cap)) if plan.protein_dir > 0 else max(0.0, min(prot, mix))
            Em = Em + new_p - prot
            EI_kcal = Em * (1.0 + P["gap"])          # the recorded gap ratio is kept
            prot = new_p
        else:                                         # isocaloric (or inside the new energy target): C and F share the rest in their ratio
            mix = (1 - J) * prot + J * tgt * bw_p * 4.0
            mix = max(prot, mix) if plan.protein_dir > 0 else min(prot, mix)   # R4: an 'increase' item never lowers intake
            new_p = min(mix, pp.PROTEIN_AMDR_MAX * Em)
            if nut_rule in ("isocaloric", "default:isocaloric") and beh.iso_compensation < 1.0:
                # R5 (PROMISS): the item states 'energy kept', the executed behaviour offsets only the share c of the added protein
                # energy by lower C + F; total energy changes by (1 - c) (new_p - prot)
                Em = Em + (1.0 - beh.iso_compensation) * (new_p - prot)
                EI_kcal = Em * (1.0 + P["gap"])
                nut_rule = f"{nut_rule}:c={beh.iso_compensation:.3f}"
            fat = (Em - new_p) * qF / (qC + qF)
            prot = new_p
            carb = Em - prot - fat
    if EI_kcal <= 0 or carb <= 0:
        raise ValueError("non-positive intake")
    shares = np.array([0.25, 0.35, 0.30, 0.10][:tr.meal_n]) * np.exp(0.15 * np.array([crn.z("meal", day, k) for k in range(tr.meal_n)]))
    shares = shares / shares.sum()
    for k, h in enumerate([7.5, 12.5, 19.0, 15.5][:tr.meal_n]):
        row = dict(eaten_at=now + timedelta(hours=h), energy_kcal=round(EI_kcal * shares[k], 1), carbs_g=round(carb * shares[k] / 4, 1),
                   protein_g=round(prot * shares[k] / 4, 1), fat_g=round(fat * shares[k] / 9, 1), nutrient_source="estimate")
        gap_rec = row["energy_kcal"] - (4 * row["carbs_g"] + 4 * row["protein_g"] + 9 * row["fat_g"])
        ev.gap_errs.append(abs(gap_rec - P["gap"] * Em * shares[k]))
        ev.rows.append(("Meal", row, (day, "meal", k)))
    ev.EI_kcal, ev.Em, ev.prot, ev.carb, ev.fat, ev.nut_rule = EI_kcal, Em, prot, carb, fat, nut_rule
    # workout
    sess_sets = plan.sets
    if bp.session_inclusion < 1.0 and plan.sets:   # R3: each repertoire exercise performed with probability q (>= 1 exercise)
        us = {ex: crn.u("sel", day, ex) for ex in plan.sets}
        sess_sets = {ex: n for ex, n in plan.sets.items() if us[ex] < bp.session_inclusion} or {min(us, key=us.get): plan.sets[min(us, key=us.get)]}
    if wd in plan.train_days and crn.u("exec", day) < bv.p_exec_week(tr, plan):
        start = now + timedelta(hours=SESSION_H)
        q = fp.q_sleep(es.last_sleep_h, R["mu_h"], R["sd_h"]) + fp.q_caf(px.c_star(caf_events, SESSION_H, W_now), R["C_hab"], float(x[fp.I_S][0]))
        A_now = x[fp.I_S] * np.exp(q)                       # observation layer only
        ev.q, ev.A = [float(v) for v in np.broadcast_to(q, (3,))], [float(v) for v in A_now]
        tt, set_rows = start, []
        prev_all = store.query("WorkoutSet", now)
        for ex, nsets in sess_sets.items():
            meta = bv.ALL_EXERCISES[ex]
            lift = meta["lift"]
            prev = [s for s in prev_all if s["exercise"] == ex and s["set_type"] == "working"]
            if ex in plan.load_fixed:                       # R6-C C1: the week's Guidance load, computed once at the decision
                w, why = plan.load_fixed[ex], "guidance_fixed"
            else:
                w, why = _next_load(prev[-1] if prev else None, ex, meta, plan, tr, bp.rir_target, P["BW0"])
            if w is not None and why != "guidance_fixed":
                if lift and meta["role"] == "direct" and lift in plan.load_rel:
                    w *= 1 + plan.load_rel[lift]
                elif ex in plan.load_rel:
                    w *= 1 + plan.load_rel[ex]
                if ex in plan.load_abs:
                    Jl, kg = plan.load_abs[ex]
                    w = (1 - Jl) * w + Jl * kg
                w = se.round_plate(w)
            ev.load_trace.append((ex, w, why))
            tgt = plan.reps_target.get(ex, bp.target_reps)
            rest = int(plan.rest_s.get(ex, pp.DEFAULT_REST_S))
            for k in range(int(nsets)):
                if meta["role"] == "direct" and w is not None:
                    rel = w / float(A_now[fp.LIFTS.index(lift)])
                    rmax = 99 if rel < 0.15 else om.max_reps(rel, lift, tr.z_reps[lift], crn.z("reps", day, ex, k), 1.0)
                    reps = om.performed_reps(tgt, rmax, bp.rir_target)
                    rir = int(min(20, max(0, rmax - reps)))
                else:
                    reps, rir = tgt, None
                tt = tt + timedelta(minutes=pp.set_minutes(rest))
                row = dict(performed_at=tt, exercise=ex, set_index=k + 1, weight_kg=w, reps=int(reps), set_type="working", rir=rir, rest_seconds=rest)
                if not ((w is None or 0 < w <= 1000) and 0 <= reps <= 1000 and (rir is None or 0 <= rir <= 20)):
                    raise ValueError("set outside FitGraph constraints")
                set_rows.append(row)
                if why == "first_exposure_ramp" and rir is not None and k + 1 < int(nsets):
                    w = se.round_plate(_next_load(row, ex, meta, plan, tr, bp.rir_target, P["BW0"])[0])
        ev.minutes = (tt - start).total_seconds() / 60.0
        ev.session, ev.set_rows, ev.sess_sets = True, set_rows, sess_sets
        ev.rows.append(("WorkoutSession", dict(started_at=start, ended_at=tt, session_type="resistance"), (day, "sess")))
        for row in set_rows:
            ev.rows.append(("WorkoutSet", row, (day, "set", row["exercise"], row["set_index"])))
    # sleep (habitual + within-person AR variation + executed shift; no caffeine term)
    es.a_slp = bp.sleep_ar_rho * es.a_slp + bp.sleep_ar_sd_h * math.sqrt(1 - bp.sleep_ar_rho ** 2) * crn.z("slp", day)
    es.a_slp = max(-pp.SLEEP_TRUNC_SD * bp.sleep_ar_sd_h, min(pp.SLEEP_TRUNC_SD * bp.sleep_ar_sd_h, es.a_slp))
    dur = tr.sleep_mean_h + es.a_slp + plan.sleep_shift_min / 60.0
    if dur <= 0.5:
        raise ValueError("sleep duration <= 0.5 h")
    st = now + timedelta(hours=bed)
    ev.rows.append(("SleepRecord", dict(sleep_start=st, sleep_end=st + timedelta(hours=dur), total_sleep_min=round(dur * 60, 1), method="app"), (day, "sleep")))
    es.last_sleep_h = dur
    ev.sleep_h = dur
    return ev

