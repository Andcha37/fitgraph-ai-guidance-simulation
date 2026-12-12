"""M09 Simulation controller (R6-M).

Input:  PersonSetup (M01), world ('0' | 'A' | 'B'), symbols and BehaviourR (common parameters, scenario), seed, days,
        optional Guidance provider (B), tolerances
Output: RunManifest dict (unchanged keys): status, trajectory, weekly records, events, decisions, adherence evaluations,
        u_log, diagnostics, integrity, leak check, record / latent outcomes, provenance, gate
Responsibility: call order, state hand-over between modules, the world's own records, traces. It holds no behaviour,
physiology or observation formula of its own (each line below calls a module or copies a value).

Weekly order (Monday): M03 Analytics -> M03 revision -> M02 base plan -> M03 self plan -> M04 (B only) -> plan of the week.
Daily order: M08 body measurement (Monday) -> M05 events -> M08 records -> M06 input -> M07 step -> Sunday: M08 weekly
record e1RM, M04 adherence evaluation. Worlds never share a plan, store or state object.
"""
from __future__ import annotations

import hashlib
import math
from datetime import timedelta

import numpy as np

import behaviour_v2 as bv
import fg_reset_physio as fp
from physiology_hall import body_weight
from fgm import gates
from fgm import m02_base_behaviour as m02
from fgm import m03_analytics_response as m03
from fgm import m04_guidance as m04
from fgm import m05_execution as m05
from fgm import m06_physio_input as m06
from fgm import m07_physiology as m07
from fgm import m08_observation as m08
from fgm.contracts import DAYS, SCHEMA


def simulate_world(P: dict, idx: int, world: str, sym: fp.Symbols, beh, seed: int, days: int = DAYS,
                   guidance_fn=None, keep_events: bool = False, rtol: float = 1e-9, atol: float = 1e-11,
                   analytics_fn=None) -> dict:
    """analytics_fn (R7): optional Analytics provider (store, now, week, bw_ref) -> (I_payload, I), called in place of
    the mock provider m03.analytics_mock. None = the frozen path unchanged. The reaction functions are not touched."""
    gate = gates.gate_for_world(sym, beh, world)
    bp = P.get("bp") or m02._bp_v2()
    crn = bv.CRN(seed, idx)
    tr, m = P["traits"], P["model"]
    if m.smm_shape is None:
        raise fp.Unidentified("SMM time shape")
    prov = dict(pid=P["pid"], world=world, schema=SCHEMA,
                analytics_source=(getattr(analytics_fn, "source", "custom") if analytics_fn else m03.ANALYTICS_SOURCE),
                model_label=gate.get("model_label"),
                guidance_source=m04.guidance_source(world, guidance_fn), fixture_label=gate["fixture_label"])
    obs = m08.Recorder(keep_events)
    store = obs.store
    x = P["x0"].copy()
    traj = np.zeros((days + 1, fp.N_STATE))
    traj[0] = x
    diag = dict(max_energy_residual=0.0, failure=None, failure_day=None, gap_err_max_kcal=0.0, smm_le_ffm=True)
    weekly, dec_log = [], []
    exposure = m06.RollingExposure()
    sd_E = tr.intake_w_sd[0]
    item_evals, week_items = [], None
    integrity = dict(sessions_executed=0, set_rows=0, sets_planned_executed=0)
    u_log = []                                                  # daily physiology input (stage 3 of the connectivity trace)
    load_trace = []                                             # R6-C: (day, exercise, first working-set load, reason) per session
    es = m05.init_state(tr, bp, crn)
    aC0, aP0 = math.log(tr.carb_share / tr.fat_share), math.log(tr.protein_share / tr.fat_share)
    net = 0.0
    plan_by_day = {}
    n_std = tr.n_plan_mean                                      # S1: own planned frequency (state under rule 'revision')

    for day in range(days):
        now = bv.T0 + timedelta(days=day)
        wd, week = day % 7, day // 7
        if wd == 0:
            I_mock, I = (analytics_fn or m03.analytics_mock)(store, now, week, P["BW0"])
            bpA = m03.response_params(beh)
            n_std = m03.revise(n_std, I, crn, week, bpA, world, beh)
            tr_w = m03.traits_of_week(tr, n_std)
            pb = m02.base_plan(tr_w, week, crn, bp)
            ps = m03.self_plan(pb, I, tr_w, week, crn, bpA, world)
            items = m04.items_for_week(world, I, I_mock, store, now, week, ps, tr, crn, bp, P["BW0"], guidance_fn)
            decs = [m04.decide(it, week, crn, beh) for it in items]
            plan, act = m04.apply(ps, items, decs, tr, crn, week, P["BW0"])
            if items and getattr(beh, "c1_load_once", False):          # R6-C C1: one Guidance load per exercise and week
                plan = m04.fix_loads(plan, ps, items, decs, store, now, tr, bp.rir_target, P["BW0"])
            if items and getattr(beh, "c2_protein_current_bw", False):  # R6-C C2: g/kg target in the recorded weight
                plan = m04.protein_basis(plan, items, decs, store, now, P["BW0"])
            dec_log.extend(dict(prov, week=week, **d, target_var=it["target_var"], direction=it["direction"], magnitude=it["magnitude"])
                           for it, d in zip(items, decs))
            for k in range(7):
                plan_by_day[week * 7 + k] = plan
            wk = dict(prov, week=week, insight_status=I["status"], n_items=len(items), n_plan_changed=len(act), n_plan_std=n_std)
            week_items = (now, items, decs)
        plan = plan_by_day[day]
        W_now = float(body_weight(x[0], x[1], x[2], x[3]))
        if wd == 0:                                             # body measurement (Mon 07:00; BIA error, Looney 2024)
            obs.rec("BodyMeasurement", m08.body_measurement(now, day, x, W_now, crn), (day, "bm"))
        ev = m05.execute_day(day, now, wd, plan, x, W_now, P, beh, crn, es, store, aC0, aP0, sd_E, bp)
        for e in ev.gap_errs:
            diag["gap_err_max_kcal"] = max(diag["gap_err_max_kcal"], e)
        for table, row, key in ev.rows:
            obs.rec(table, row, key)
        if ev.session:
            integrity["sessions_executed"] += 1
            integrity["set_rows"] += len(ev.set_rows)
            integrity["sets_planned_executed"] += int(sum(int(v) for v in ev.sess_sets.values()))
            load_trace.extend((day, *t) for t in ev.load_trace)
        u, u_entry, wq = exposure.day_input(ev, x, W_now, P, sym, bp, tr.age)
        u_log.append(u_entry)
        try:
            xn, dg = m07.step(m, x, u, day, rtol, atol)
        except m07.StateError as e:
            diag["failure"], diag["failure_day"] = str(e), day
            traj = traj[: day + 1]
            break
        net += m07.net_energy_increment(m, x, u, day, dg)       # trapezoid diagnostic only
        x = xn
        diag["max_energy_residual"] = max(diag["max_energy_residual"], abs(dg["energy_residual"]))
        diag["smm_le_ffm"] &= bool(x[fp.I_M] <= x[fp.I_L])
        traj[day + 1] = x
        if wd == 6:
            w_end = now + timedelta(days=1)
            V7 = wq["V7"]
            weekly.append(dict(wk, **fp.outcomes(m, x), e1rm=m08.record_e1rm(store, w_end - timedelta(days=7), w_end),
                               sessions=wq["sessions"], V_bench=V7[0], V_squat=V7[1], V_deadlift=V7[2],
                               wbar_load=wq["wbar"].tolist(), rir_bar=wq["rir_bar"], protein_g_per_kg_7d=wq["P7"], gM=wq["gM"], fP=wq["fP"],
                               EI_kcal=ev.EI_kcal, sleep_h=ev.sleep_h, E_ex_kj=wq["E_ex"]))
            if week_items is not None:
                ws, its, dcs = week_items
                item_evals.extend(dict(prov, week=week, **m04.evaluate_item(it, dc, store, ws, dc.get("bw_ref", P["BW0"]))) for it, dc in zip(its, dcs))
                week_items = None
    end = bv.T0 + timedelta(days=len(traj) - 1)
    primary = m08.record_e1rm(store, end - timedelta(days=28), end)
    leak = obs.leak_max_seconds()
    status = "completed" if diag["failure"] is None else "failed"
    return dict(world=world, status=status, days_completed=len(traj) - 1, x_final=x, traj=traj,
                traj_hash=hashlib.sha256(traj.tobytes()).hexdigest()[:16], weekly=weekly, events=dict(obs.events), decisions=dec_log,
                item_evaluations=item_evals, u_log=u_log, load_trace=load_trace, diag=diag, integrity=integrity, leak_max_seconds=leak,
                primary_e1rm=primary, record_e1rm={l: v["value"] for l, v in primary.items()},
                latent_secondary=fp.outcomes(m, x), outcomes=fp.outcomes(m, x), event_rows=obs.ev_rows, provenance=prov, gate=gate)
