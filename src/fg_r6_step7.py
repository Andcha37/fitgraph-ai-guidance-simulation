"""FG-RESET-001-R6-M M5 step 7: A / 0 technical pilot and the export / comparison of the offline Analytics interface check
(docs/fg_reset_001_r6m_step7_prereg.md).

  py -3.13 src/fg_r6_step7.py pilot        demo 10 (per person, committed) + demo 40 (aggregates) -> calibration/fg_r6_a_pilot.json
  py -3.13 src/fg_r6_step7.py knhanes      local KNHANES 40 (aggregates only) -> results/fg_reset/fg_r6_a_pilot_knhanes.json
  py -3.13 src/fg_r6_step7.py export       A-world records + mock insights of the 10 pilot persons -> results/fg_reset/r6_a_interface_events.json.gz
  <backend venv> src/fg_r6_a_interface.py  real build_training_evidence per Monday -> results/fg_reset/r6_a_interface_evidence.json
  py -3.13 src/fg_r6_step7.py compare      insight_from_evidence vs mock insight -> results/fg_reset/fg_r6_a_interface.json
No B world, no LLM call, no parameter change.
"""
from __future__ import annotations

import collections
import gzip
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r6_a_pilot.json")
OUT_KN = os.path.join(ROOT, "results", "fg_reset", "fg_r6_a_pilot_knhanes.json")
EXPORT = os.path.join(ROOT, "results", "fg_reset", "r6_a_interface_events.json.gz")
EVID = os.path.join(ROOT, "results", "fg_reset", "r6_a_interface_evidence.json")
OUT_IF = os.path.join(ROOT, "results", "fg_reset", "fg_r6_a_interface.json")
SEED = fc.SEED
N_TRY = 40
N_PILOT = 10
OUTS = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift")
AGE_BINS = ((18, 30, "18-29"), (30, 40, "30-39"), (40, 50, "40-49"), (50, 65, "50-64"))


def _J(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return dict(n=0)
    a = np.array(v, float)
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None, min=float(a.min()),
                q25=float(np.quantile(a, 0.25)), median=float(np.median(a)), q75=float(np.quantile(a, 0.75)), max=float(a.max()),
                share_zero=float(np.mean(np.abs(a) < 1e-12)))


def _age_group(age):
    for lo, hi, lab in AGE_BINS:
        if lo <= age < hi:
            return lab
    return "other"


def summarise_run(R: dict, P: dict) -> dict:
    """Behaviour and outcome summary of one world from its manifest (records = what FitGraph sees)."""
    rows = R["event_rows"]
    days = R["days_completed"]
    weeks = days / 7.0
    sets = [r for r in rows if r["table"] == "WorkoutSet" and r["set_type"] == "working" and r["reps"] > 0]
    direct = collections.Counter(bv.ALL_EXERCISES[r["exercise"]]["lift"] for r in sets
                                 if bv.ALL_EXERCISES[r["exercise"]]["role"] == "direct")
    meals = [r for r in rows if r["table"] == "Meal"]
    sleep = [r for r in rows if r["table"] == "SleepRecord"]
    x0 = fp.outcomes(P["model"], P["x0"])
    out = dict(status=R["status"], days=days, failure=R["diag"]["failure"], failure_day=R["diag"]["failure_day"],
               change={k: R["outcomes"][k] - x0[k] for k in OUTS},
               sessions_per_week=sum(1 for r in rows if r["table"] == "WorkoutSession") / weeks,
               sets_per_week=len(sets) / weeks, direct_sets_per_week={l: direct.get(l, 0) / weeks for l in fp.LIFTS},
               intake_kcal_per_day=sum(r["energy_kcal"] for r in meals) / days,
               session_energy_kj_per_day=float(np.mean([u["E_ex"] for u in R["u_log"]])),
               sleep_h=float(np.mean([r["total_sleep_min"] for r in sleep])) / 60.0,
               e1rm_week52={l: dict(status=v["status"], value=v["value"]) for l, v in R["primary_e1rm"].items()},
               n_std_first=R["weekly"][0]["n_plan_std"] if R["weekly"] else None,
               n_std_last=R["weekly"][-1]["n_plan_std"] if R["weekly"] else None,
               valid_insight_weeks=sum(w["insight_status"] == "valid" for w in R["weekly"]),
               max_energy_residual=R["diag"]["max_energy_residual"], smm_le_ffm=R["diag"]["smm_le_ffm"], leak=R["leak_max_seconds"])
    return out


def trajectory(R: dict) -> dict:
    return {k: [w[k] for w in R["weekly"]] for k in OUTS + ("sessions",)}


def run_population(source: str, keep_persons: int = 0) -> dict:
    t0 = time.time()
    sym, beh = fe.s2_reference()
    gate = fe.gate_for_world(sym, beh, "A")
    if source == "knhanes":
        import fg_s3_population as kp
        pop, nut = kp.knhanes_population(N_TRY, SEED)
        opl = json.load(open(fe.OPL))["fits"]
        setup = lambda i: fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
    else:
        setup = lambda i: c2.setup(i, sym, beh, n=N_TRY)
    fails, persons, kept = collections.Counter(), [], []
    demog_fail = collections.Counter()
    for i in range(N_TRY):
        P, info = setup(i)
        if P is None:
            fails[str(info.get("failure"))] += 1
            demog_fail[f"{info.get('sex')}|{_age_group(info.get('age', 0))}"] += 1
            continue
        W = {w: fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS, keep_events=True) for w in ("0", "A")}
        s = {w: summarise_run(W[w], P) for w in W}
        rec = dict(idx=i, sex=info["sex"], age_group=_age_group(info["age"]), lifts=list(P["traits"].lifts_done), worlds=s)
        persons.append(rec)
        if len(kept) < keep_persons:
            kept.append(dict(rec, trajectory={w: trajectory(W[w]) for w in W}))
    done = [p for p in persons if all(p["worlds"][w]["status"] == "completed" for w in ("0", "A"))]
    agg = dict(source=source, reference=beh.model_label, gate_status_boundary={k: v for k, v in (gate["status"] or {}).items()
                                                                                   if any(t in str(v) for t in ("boundary", "constraint"))},
               persons_tried=N_TRY, setup_failures=dict(fails), setup_failures_by_sex_age=dict(demog_fail), persons_run=len(persons),
               run_failures=[dict(idx=p["idx"], **{w: dict(status=p["worlds"][w]["status"], day=p["worlds"][w]["failure_day"],
                                                           reason=p["worlds"][w]["failure"]) for w in ("0", "A")})
                             for p in persons if p not in done] if source != "knhanes" else
               len([p for p in persons if p not in done]),
               completed=len(done), completed_by_sex_age=dict(collections.Counter(f"{p['sex']}|{p['age_group']}" for p in done)))
    for w in ("0", "A"):
        agg[f"world_{w}"] = dict(
            change={k: _stats([p["worlds"][w]["change"][k] for p in done]) for k in OUTS},
            sessions_per_week=_stats([p["worlds"][w]["sessions_per_week"] for p in done]),
            sets_per_week=_stats([p["worlds"][w]["sets_per_week"] for p in done]),
            direct_sets_per_week={l: _stats([p["worlds"][w]["direct_sets_per_week"][l] for p in done]) for l in fp.LIFTS},
            intake_kcal_per_day=_stats([p["worlds"][w]["intake_kcal_per_day"] for p in done]),
            session_energy_kj_per_day=_stats([p["worlds"][w]["session_energy_kj_per_day"] for p in done]),
            sleep_h=_stats([p["worlds"][w]["sleep_h"] for p in done]),
            e1rm_week52={l: dict(status=dict(collections.Counter(p["worlds"][w]["e1rm_week52"][l]["status"] for p in done)),
                                 value=_stats([p["worlds"][w]["e1rm_week52"][l]["value"] for p in done])) for l in fp.LIFTS},
            n_std_changed=sum(p["worlds"][w]["n_std_first"] != p["worlds"][w]["n_std_last"] for p in done),
            valid_insight_weeks=_stats([p["worlds"][w]["valid_insight_weeks"] for p in done]),
            max_energy_residual=max((p["worlds"][w]["max_energy_residual"] for p in done), default=None),
            smm_le_ffm_all=all(p["worlds"][w]["smm_le_ffm"] for p in done), leak_max=max((p["worlds"][w]["leak"] for p in done), default=None))
    agg["A_minus_0"] = dict(
        change={k: _stats([p["worlds"]["A"]["change"][k] - p["worlds"]["0"]["change"][k] for p in done]) for k in OUTS},
        sessions_per_week=_stats([p["worlds"]["A"]["sessions_per_week"] - p["worlds"]["0"]["sessions_per_week"] for p in done]),
        sets_per_week=_stats([p["worlds"]["A"]["sets_per_week"] - p["worlds"]["0"]["sets_per_week"] for p in done]),
        intake_kcal_per_day=_stats([p["worlds"]["A"]["intake_kcal_per_day"] - p["worlds"]["0"]["intake_kcal_per_day"] for p in done]),
        sleep_h=_stats([p["worlds"]["A"]["sleep_h"] - p["worlds"]["0"]["sleep_h"] for p in done]))
    if keep_persons:
        agg["pilot_persons"] = kept
    agg["seconds"] = round(time.time() - t0, 1)
    return agg


def pilot():
    out = dict(stage="FG-RESET-001-R6-M M5 step 7", prereg="docs/fg_reset_001_r6m_step7_prereg.md", guidance="none (worlds 0 and A)",
               note="model output under literature-synthesis parameters; technical pilot; not an effect of FitGraph on real users")
    sym, beh = fe.s2_reference()
    first = []
    for i in range(N_TRY):                                     # the 10 pilot persons = first 10 successful set-ups
        P, _ = c2.setup(i, sym, beh, n=N_TRY)
        if P is not None:
            first.append(i)
        if len(first) == N_PILOT:
            break
    demo = run_population("demo", keep_persons=N_PILOT)
    ten = [p for p in demo["pilot_persons"]]
    out["pilot_10"] = dict(idx=[p["idx"] for p in ten], persons=ten)
    s2 = json.load(open(os.path.join(ROOT, "calibration", "fg_s2_pilot.json")))["S2_reference"]["A_change"]
    mine = {k: _stats([p["worlds"]["A"]["change"][k] for p in ten]) for k in OUTS}
    out["consistency_with_S2_pilot_A"] = dict(equal=all(mine[k]["mean"] == s2[k]["mean"] and mine[k]["sd"] == s2[k]["sd"] for k in OUTS),
                                               mean_A_change_here={k: mine[k]["mean"] for k in OUTS}, mean_A_change_S2={k: s2[k]["mean"] for k in OUTS})
    out["pilot_10_aggregate"] = {k: v for k, v in run_summary(ten).items()}
    out["demo_40"] = {k: v for k, v in demo.items() if k != "pilot_persons"}
    json.dump(out, open(OUT, "w"), indent=1, default=_J)
    print("pilot done; S2 consistency", out["consistency_with_S2_pilot_A"]["equal"], demo["seconds"], "s")


def run_summary(persons):
    return {w: {k: _stats([p["worlds"][w]["change"][k] for p in persons]) for k in OUTS} for w in ("0", "A")} | {
        "A_minus_0": {k: _stats([p["worlds"]["A"]["change"][k] - p["worlds"]["0"]["change"][k] for p in persons]) for k in OUTS}}


def knhanes():
    os.makedirs(os.path.dirname(OUT_KN), exist_ok=True)
    o = run_population("knhanes")
    json.dump(o, open(OUT_KN, "w"), indent=1, default=_J)
    print("knhanes done", o["completed"], o["seconds"], "s")


# ------------------------------------------------------------------ offline Analytics interface check
def export():
    sym, beh = fe.s2_reference()
    persons, i = [], 0
    while len(persons) < N_PILOT and i < N_TRY:
        P, _ = c2.setup(i, sym, beh, n=N_TRY)
        if P is not None:
            log = []
            orig = bv.insight_from_mock

            def wrap(I, __o=orig):
                out = __o(I)
                log.append(out)
                return out
            bv.insight_from_mock = wrap
            try:
                R = fe.simulate_world(P, i, "A", sym, beh, SEED, days=fe.DAYS, keep_events=True)
            finally:
                bv.insight_from_mock = orig
            persons.append(dict(idx=i, rows=R["event_rows"], mock_insight=log))
        i += 1
    os.makedirs(os.path.dirname(EXPORT), exist_ok=True)
    with gzip.open(EXPORT, "wt", encoding="utf-8") as f:
        json.dump(dict(t0=bv.T0.isoformat(), days=fe.DAYS, ts_field=bv.TS_FIELD, persons=persons), f, default=str)
    print("exported", len(persons), "persons", sum(len(p["rows"]) for p in persons), "rows")


def compare():
    ev = json.load(open(EVID))
    with gzip.open(EXPORT, "rt", encoding="utf-8") as f:
        ex = json.load(f)
    mock = {str(p["idx"]): p["mock_insight"] for p in ex["persons"]}
    st_eq, ds, dsl, n, dis = 0, [], [], 0, []
    status_pairs = collections.Counter()
    for pid, weeks in ev["persons"].items():
        for k_str, e in weeks["evidence"].items():
            k = int(k_str)
            real = bv.insight_from_evidence(e.get("evidence"), e.get("error"))
            m = mock[pid][k]
            n += 1
            status_pairs[f"{m['status']}|{real['status']}"] += 1
            st_eq += m["status"] == real["status"]
            if m["sessions_4wk_mean"] is not None and real["sessions_4wk_mean"] is not None:
                ds.append(abs(m["sessions_4wk_mean"] - real["sessions_4wk_mean"]))
                if ds[-1] > 1e-9:
                    dis.append(dict(person=pid, week=k, feature="sessions_4wk_mean", mock=m["sessions_4wk_mean"], real=real["sessions_4wk_mean"]))
            if m["sleep_mean_h"] is not None and real["sleep_mean_h"] is not None:
                dsl.append(abs(m["sleep_mean_h"] - real["sleep_mean_h"]))
                if dsl[-1] > 1 / 60:
                    dis.append(dict(person=pid, week=k, feature="sleep_mean_h", mock=m["sleep_mean_h"], real=real["sleep_mean_h"]))
            elif (m["sleep_mean_h"] is None) != (real["sleep_mean_h"] is None):
                dis.append(dict(person=pid, week=k, feature="sleep_mean_h", mock=m["sleep_mean_h"], real=real["sleep_mean_h"]))
    res = dict(mondays_compared=n, status_equal_share=st_eq / n if n else None, status_pairs_mock_real=dict(status_pairs),
               sessions_4wk_mean=dict(n=len(ds), max_abs=max(ds, default=None), mean_abs=float(np.mean(ds)) if ds else None,
                                      share_equal_1e9=float(np.mean(np.array(ds) <= 1e-9)) if ds else None),
               sleep_mean_h=dict(n=len(dsl), max_abs_h=max(dsl, default=None), mean_abs_h=float(np.mean(dsl)) if dsl else None,
                                 share_within_1min=float(np.mean(np.array(dsl) <= 1 / 60)) if dsl else None),
               disagreements_first=dis[:40], n_disagreements=len(dis), write_stats=ev.get("write_stats"), isolation=ev.get("isolation"))
    json.dump(res, open(OUT_IF, "w"), indent=1, default=_J)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements_first"}, indent=1, default=_J))


if __name__ == "__main__":
    {"pilot": pilot, "knhanes": knhanes, "export": export, "compare": compare}[sys.argv[1]]()
