"""FG-P4-002 checks B1-B8 and FG-P5-001a checks P1-P6 (docs/validation_p3_004_prereg.md).
Output: results/p4_002/checks.json (local). Synthetic fixture population only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv
import pilot_engine as pe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "p4_002")


def _person(pop, i, cfg, bp, seed, opl, lat, zr):
    return pe.setup_person(pop.iloc[i].to_dict(), i, cfg, bp, seed, zr[i], opl, lat)


def b3_bidirectional() -> dict:
    tr = bv.PersonTraits(pid="t", sex="M", age=30, height_cm=175, n0=3, lifts_done=("bench", "squat", "deadlift"), sets_per_ex=3,
                         accessories=(), sleep_mean_h=6.5, bedtime_h=23.5, caffeine_mg=300, caffeine_times_h=(9.0, 16.0),
                         carb_share=.55, protein_share=.15, fat_share=.3, z_reps={l: 0.0 for l in bv.LIFTS}, p_exec=.9, meal_n=3)
    crn = bv.CRN(1, 1)
    ps = bv.WeekPlan(train_days=[0, 2, 4], sets={"barbell_bench_press": 3, "barbell_back_squat": 3, "barbell_deadlift": 3})
    cases = [("sessions_per_week", "increase", 1, lambda p: len(p.train_days), 3), ("sessions_per_week", "decrease", 1, lambda p: len(p.train_days), 3),
             ("sets_bench", "increase", 2, lambda p: p.sets["barbell_bench_press"], 3), ("sets_bench", "decrease", 2, lambda p: p.sets["barbell_bench_press"], 3),
             ("load_squat", "increase", 0.05, lambda p: p.load_rel.get("squat", 0), 0), ("load_squat", "decrease", 0.05, lambda p: p.load_rel.get("squat", 0), 0),
             ("energy_rel", "increase", 0.1, lambda p: p.energy_rel, 0), ("energy_rel", "decrease", 0.1, lambda p: p.energy_rel, 0),
             ("bedtime", "increase", 30, lambda p: p.sleep_shift_min, 0), ("bedtime", "decrease", 30, lambda p: p.sleep_shift_min, 0),
             ("caffeine_rel", "increase", 0.25, lambda p: p.caffeine_rel, 0), ("caffeine_rel", "decrease", 0.25, lambda p: p.caffeine_rel, 0)]
    out, ok = [], True
    for tv, dirn, mag, get, ref in cases:
        it = dict(item_id=f"x-{tv}-{dirn}", domain=tv, target_var=tv, direction=dirn, magnitude=mag, unit="", valid_days=7)
        p = bv.apply_guidance(ps, [it], [dict(J=1.0, start_weekday=0)], tr, crn, 1, 80.0)
        v = get(p)
        good = (v > ref) if dirn == "increase" else (v < ref)
        ok = ok and good
        out.append(dict(target=tv, direction=dirn, before=ref, after=v, moved_as_stated=bool(good)))
    # caffeine timing and protein (one direction each by definition)
    it = dict(item_id="t-caf", target_var="caffeine_latest_h", direction="decrease", magnitude=14.0)
    p = bv.apply_guidance(ps, [it], [dict(J=1.0, start_weekday=0)], tr, crn, 1, 80.0)
    out.append(dict(target="caffeine_latest_h", after=p.caffeine_latest_h, moved_as_stated=p.caffeine_latest_h == 14.0))
    it = dict(item_id="t-prot", target_var="protein_g_per_kg", direction="increase", magnitude=1.6)
    p = bv.apply_guidance(ps, [it], [dict(J=0.5, start_weekday=0)], tr, crn, 1, 80.0)
    out.append(dict(target="protein_g_per_kg", after=p.protein_mix, moved_as_stated=p.protein_mix == (0.5, 1.6)))
    ok = ok and all(o["moved_as_stated"] for o in out)
    # J = 0 -> plan unchanged
    p0 = bv.apply_guidance(ps, [dict(item_id="z", target_var="energy_rel", direction="increase", magnitude=0.1)], [dict(J=0.0, start_weekday=0)], tr, crn, 1, 80)
    ok = ok and p0.energy_rel == 0 and p0.train_days == ps.train_days
    return dict(cases=out, pass_=bool(ok))


def main(n_pairs: int = 6, seed: int = 20261207):
    os.makedirs(OUT, exist_ok=True)
    opl = json.load(open(pe.OPL))["fits"]
    lat = json.load(open(pe.LAT))
    pop = pe.demo_population(n_pairs, seed)
    zr = pe.residual_ranks(pop, opl)
    cfg = pe.PhysioConfig()
    res = {}
    # B1 null, B2 guidance off: full 364 days
    b1, b2, p1, leak, meal_err, sch = [], [], [], [], [], []
    for i in range(n_pairs):
        P, info = _person(pop, i, cfg, bv.params_for("null"), seed, opl, lat, zr)
        if P is None:
            continue
        A = pe.simulate_world(P, i, "A", bv.params_for("null"), cfg, seed, keep_events=True)
        B = pe.simulate_world(P, i, "B", bv.params_for("null"), cfg, seed, keep_events=True)
        Boff = pe.simulate_world(P, i, "B", bv.params_for("mid"), cfg, seed, guidance_on=False)
        b1.append(A["traj_hash"] == B["traj_hash"] and A["events"] == B["events"] and len(B["decisions"]) > 0)
        b2.append(A["traj_hash"] == Boff["traj_hash"])
        P2, _ = _person(pop, i, cfg, bv.params_for("null"), seed, opl, lat, zr)
        p1.append(pe.s3.model_hash(P["model"]) == pe.s3.model_hash(P2["model"]) and np.array_equal(P["x0"], P2["x0"]))
        leak.append(max(A["leak_max_seconds"], B["leak_max_seconds"]))
        meal_err.append(max(A["diag"].get("meal_sum_err_max", 0), B["diag"].get("meal_sum_err_max", 0)))
        ev = pd.DataFrame(A["event_rows"])
        ws = ev[ev.table == "WorkoutSet"]
        bad = ((ws.weight_kg < 0) | (ws.weight_kg > 1000) | (ws.reps < 0) | (ws.reps > 1000) | (ws.rir < 0) | (ws.rir > 20)).sum()
        cf = ev[ev.table == "CaffeineIntake"]
        bad += ((cf.caffeine_mg < 0) | (cf.caffeine_mg > 2000)).sum() if len(cf) else 0
        sl = ev[ev.table == "SleepRecord"]
        bad += (pd.to_datetime(sl.sleep_end) <= pd.to_datetime(sl.sleep_start)).sum()
        ml = ev[ev.table == "Meal"]
        bad += ((ml.carbs_g < 0) | (ml.protein_g < 0) | (ml.fat_g < 0) | (ml.energy_kcal < 0)).sum()
        sch.append(int(bad))
    res["B1"] = dict(n=len(b1), pass_=bool(all(b1)))
    res["B2"] = dict(n=len(b2), pass_=bool(all(b2)))
    res["P1"] = dict(pass_=bool(all(p1)))
    res["B5_leak"] = dict(max_seconds_accessed_after_decision=float(max(leak)), pass_=bool(max(leak) < 0))
    res["B6"] = dict(constraint_violations=int(sum(sch)), meal_sum_err_max_kcal=float(max(meal_err)), pass_=bool(sum(sch) == 0 and max(meal_err) <= 1.0))
    # B5 load selection independent of latent S: change S0, compare first-session loads
    P, info = _person(pop, 0, cfg, bv.params_for("mid"), seed, opl, lat, zr)
    A = pe.simulate_world(P, 0, "A", bv.params_for("mid"), cfg, seed, days=7, keep_events=True)
    P["x0"] = P["x0"].copy()
    P["x0"][pe.s3.I_S] *= 1.5
    A2 = pe.simulate_world(P, 0, "A", bv.params_for("mid"), cfg, seed, days=7, keep_events=True)
    e1 = pd.DataFrame(A["event_rows"]).query("table == 'WorkoutSet'")
    e2 = pd.DataFrame(A2["event_rows"]).query("table == 'WorkoutSet'")
    first = lambda e: e[e.performed_at == e.performed_at.min()].weight_kg.tolist() if len(e) else []
    same_first = first(e1) == first(e2) and len(e1) > 0
    reps_differ = e1.reps.tolist() != e2.reps.tolist()
    res["B5_load"] = dict(first_set_loads=first(e1), reps_differ_as_expected=bool(reps_differ), pass_=bool(same_first))
    res["B5"] = dict(pass_=bool(res["B5_leak"]["pass_"] and res["B5_load"]["pass_"]))
    # B3
    res["B3"] = b3_bidirectional()
    # B4
    ok = True
    for h in (0.0, 0.02, 0.2):
        for npri in (0, 10, 100):
            ok = ok and abs(bv.decision_probs(bv.BehaviourParamsV2(habituation=h), npri).sum() - 1) <= 1e-12
    crn = bv.CRN(1, 2)
    Js = [bv.decide(dict(item_id=f"i{k}"), 0, crn, bv.params_for("high"), 1)["J"] for k in range(500)]
    res["B4"] = dict(J_min=min(Js), J_max=max(Js), pass_=bool(ok and min(Js) >= 0 and max(Js) <= 1))
    # B7 CRN
    c1, c2 = bv.CRN(9, 3), bv.CRN(9, 3)
    a = [c1.u("exec", d) for d in range(50)]
    _ = [c2.u("guidD", d, "x") for d in range(77)]       # different number of earlier draws
    b = [c2.u("exec", d) for d in range(50)]
    res["B7"] = dict(pass_=bool(a == b))
    # B8 frequencies 1..7
    rows = []
    for n0 in range(1, 8):
        r = pop.iloc[0].to_dict()
        r["rt_days_label"] = str(n0)
        r["pid"] = f"freq{n0}"
        P, info = pe.setup_person(r, 100 + n0, cfg, bv.params_for("mid"), seed, zr[0], opl, lat)
        A = pe.simulate_world(P, 100 + n0, "A", bv.params_for("mid"), cfg, seed, days=28)
        rows.append(dict(n0=n0, sessions_true_28d=A["events"].get(("WorkoutSession", "true"), 0), failure=A["diag"]["failure"]))
    res["B8"] = dict(rows=rows, pass_=bool(all(r["failure"] is None and r["sessions_true_28d"] > 0 for r in rows)))
    json.dump(res, open(os.path.join(OUT, "checks.json"), "w"), indent=2, default=str)
    for k, v in res.items():
        print(k, "PASS" if v.get("pass_") else "FAIL", {kk: vv for kk, vv in v.items() if kk not in ("cases", "rows")})
    print(json.dumps(res["B8"]["rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
