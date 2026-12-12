"""FG-RESET-001-R6-C final integrated 52-week technical pilot on the frozen reference R6-C4E (fe.r6c4_reference("main", "E")).

Same persons and seeds as the earlier pilots: demo (first 10 set-up persons of 40) and local KNHANES (40). Worlds A
(Analytics only) and B (Analytics + Guidance), 364 days, CRN, rule-based mock Analytics / Guidance, no LLM call.
  py -3.13 src/fg_r6c_final.py demo      -> calibration/fg_r6c_final_pilot_demo.json
  py -3.13 src/fg_r6c_final.py knhanes   -> results/fg_reset/fg_r6c_final_pilot_knhanes.json (local, aggregates only)
Technical check under literature-synthesis parameters; not an effect of FitGraph on users.
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_checks as c2  # noqa: E402
import fg_r6c_checks as ck  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

CAL = os.path.join(fe.ROOT, "calibration")
LOCAL = os.path.join(fe.ROOT, "results", "fg_reset")
SEED = c2.SEED
WORLDS = ("A", "B")
OUTS = ("S_bench", "S_squat", "S_deadlift", "SMM", "FM", "BF_pct", "W", "FFM", "L")
CHECK_DAYS = {"w4": 28, "w12": 84, "w26": 182, "w52": 364}


def _outs(m, x):
    o = fp.outcomes(m, x)
    o["BF_pct"] = 100.0 * o["FM"] / o["W"]
    return o


def _band(a):
    return "18-29" if a < 30 else "30-39" if a < 40 else "40-49" if a < 50 else "50-64"


def _episodes(flags):
    out, k = [], 0
    for f in list(flags) + [False]:
        if f:
            k += 1
        elif k:
            out.append(k)
            k = 0
    return out


def run_person(P, i, sym, beh, info):
    rec = {}
    m = P["model"]
    o0 = _outs(m, P["x0"])
    for w in WORLDS:
        R = fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS, keep_events=True)
        s = ck._summ(R, P)
        tr = R["traj"]
        ok = R["status"] == "completed"
        fin = _outs(m, tr[-1]) if ok else None
        traj = {k: {o: _outs(m, tr[d])[o] - o0[o] for o in OUTS} for k, d in CHECK_DAYS.items() if d < len(tr)}
        g = np.array([u["g"] for u in R["u_log"]], float)
        gM = np.array([u["gM"] for u in R["u_log"]], float)
        T = tr[:len(g), fp.I_T]
        dec = {l: _episodes((g[:, j] == 0.0) & (T[:, j] > 0.0)) for j, l in enumerate(fp.LIFTS)}
        stop = _episodes((g.sum(axis=1) == 0.0) & (gM == 0.0))
        smm_dec = _episodes((gM == 0.0) & (tr[:len(gM), fp.I_M] > m.M_ref)) if m.M_ref is not None else []
        finite = bool(np.all(np.isfinite(tr)))
        rec[w] = dict(status=R["status"], failure=R["diag"]["failure"], finite=finite,
                      none_outcome=any(v is None for v in (fin or {}).values()) if ok else True,
                      initial=o0, final=fin, change={o: fin[o] - o0[o] for o in OUTS} if ok else None, traj=traj,
                      sessions_per_week=s["sessions_per_week"], sets_per_week=s["sets_per_week"], intake_kcal=s["intake_kcal"],
                      protein_g=s["protein_g"], items=s["items"], items_J=s["items_J"], fixed_load_sessions=s["fixed_load_sessions"],
                      detrain_lift={l: dict(episodes=len(e), days=int(sum(e)), max=max(e, default=0)) for l, e in dec.items()},
                      stop_all=dict(episodes=len(stop), days=int(sum(stop)), max=max(stop, default=0)),
                      smm_detrain=dict(episodes=len(smm_dec), days=int(sum(smm_dec))),
                      max_energy_residual=s["max_energy_residual"], leak=s["leak"], traj_hash=s["traj_hash"],
                      smm_le_ffm=R["diag"]["smm_le_ffm"],
                      T_min=float(tr[:, fp.I_T].min()), T_final=[float(v) for v in tr[-1, fp.I_T]])
    rec["sex"], rec["age"], rec["n0"] = info["sex"], info["age"], P["traits"].n0
    rec["lifts_done"] = list(P["traits"].lifts_done)
    return rec


def _st(v):
    return ck._stats(v)


def aggregate(persons):
    ids = [i for i, r in persons.items() if all(r[w]["status"] == "completed" for w in WORLDS)]
    agg = dict(persons=len(persons), completed=len(ids),
               failures=dict(collections.Counter(str(r[w]["failure"]) for r in persons.values() for w in WORLDS if r[w]["status"] != "completed")))
    for w in WORLDS:
        a = dict(initial={o: _st([persons[i][w]["initial"][o] for i in ids]) for o in OUTS},
                 final={o: _st([persons[i][w]["final"][o] for i in ids]) for o in OUTS},
                 change={o: _st([persons[i][w]["change"][o] for i in ids]) for o in OUTS},
                 traj={k: {o: _st([persons[i][w]["traj"][k][o] for i in ids]) for o in OUTS} for k in CHECK_DAYS},
                 sessions_per_week=_st([persons[i][w]["sessions_per_week"] for i in ids]),
                 sets_per_week=_st([persons[i][w]["sets_per_week"] for i in ids]),
                 intake_kcal=_st([persons[i][w]["intake_kcal"] for i in ids]),
                 protein_g=_st([persons[i][w]["protein_g"] for i in ids]))
        a["detraining"] = dict(
            lift_episodes_per_person=_st([sum(persons[i][w]["detrain_lift"][l]["episodes"] for l in fp.LIFTS) for i in ids]),
            lift_days_per_person=_st([sum(persons[i][w]["detrain_lift"][l]["days"] for l in fp.LIFTS) for i in ids]),
            lift_max_episode_days=max((persons[i][w]["detrain_lift"][l]["max"] for i in ids for l in fp.LIFTS), default=0),
            persons_with_any_lift_detraining=sum(1 for i in ids if any(persons[i][w]["detrain_lift"][l]["episodes"] for l in fp.LIFTS)),
            stop_all_days_per_person=_st([persons[i][w]["stop_all"]["days"] for i in ids]),
            stop_all_max_episode_days=max((persons[i][w]["stop_all"]["max"] for i in ids), default=0),
            smm_detrain_days_per_person=_st([persons[i][w]["smm_detrain"]["days"] for i in ids]))
        # in-programme lift relative strength change
        rel = collections.defaultdict(list)
        for i in ids:
            r = persons[i]
            for l in fp.LIFTS:
                key = "in_programme" if l in r["lifts_done"] else "not_in_programme"
                rel[f"{key}|all"].append(r[w]["final"][f"S_{l}"] / r[w]["initial"][f"S_{l}"] - 1.0)
                rel[f"{key}|{_band(r['age'])}"].append(r[w]["final"][f"S_{l}"] / r[w]["initial"][f"S_{l}"] - 1.0)
                rel[f"{key}|{r['sex']}"].append(r[w]["final"][f"S_{l}"] / r[w]["initial"][f"S_{l}"] - 1.0)
        a["strength_rel_change"] = {k: _st(v) for k, v in sorted(rel.items())}
        # groups: sex, age band, weekly sets (tertiles), sessions per week
        sets = np.array([persons[i][w]["sets_per_week"] for i in ids])
        cuts = np.quantile(sets, [1 / 3, 2 / 3]) if len(sets) else [0, 0]
        groups = collections.defaultdict(list)
        for i in ids:
            r = persons[i]
            spw = r[w]["sessions_per_week"]
            sp = r[w]["sets_per_week"]
            for g in (f"sex|{r['sex']}", f"age|{_band(r['age'])}",
                      f"sets_tertile|{'low' if sp <= cuts[0] else 'mid' if sp <= cuts[1] else 'high'}",
                      f"sessions|{'<2' if spw < 2 else '2-3' if spw < 3 else '>=3'}"):
                groups[g].append(i)
        a["groups"] = {g: dict(n=len(v), change={o: _st([persons[i][w]["change"][o] for i in v]) for o in OUTS})
                       for g, v in sorted(groups.items())}
        a["group_cuts_sets_per_week"] = [float(c) for c in cuts]
        agg[w] = a
    agg["B_minus_A"] = dict(
        final={o: _st([persons[i]["B"]["change"][o] - persons[i]["A"]["change"][o] for i in ids]) for o in OUTS},
        traj={k: {o: _st([persons[i]["B"]["traj"][k][o] - persons[i]["A"]["traj"][k][o] for i in ids]) for o in OUTS} for k in CHECK_DAYS},
        sessions_per_week=_st([persons[i]["B"]["sessions_per_week"] - persons[i]["A"]["sessions_per_week"] for i in ids]),
        sets_per_week=_st([persons[i]["B"]["sets_per_week"] - persons[i]["A"]["sets_per_week"] for i in ids]),
        protein_g=_st([persons[i]["B"]["protein_g"] - persons[i]["A"]["protein_g"] for i in ids]),
        sign_counts={o: dict(positive=sum(persons[i]["B"]["change"][o] > persons[i]["A"]["change"][o] for i in ids),
                             zero=sum(persons[i]["B"]["change"][o] == persons[i]["A"]["change"][o] for i in ids),
                             negative=sum(persons[i]["B"]["change"][o] < persons[i]["A"]["change"][o] for i in ids)) for o in OUTS})
    agg["checks"] = dict(
        all_completed=len(ids) == len(persons), all_finite=all(persons[i][w]["finite"] for i in persons for w in WORLDS),
        no_none_outcome=not any(persons[i][w]["none_outcome"] for i in persons for w in WORLDS),
        same_initial_A_B=all(persons[i]["A"]["initial"] == persons[i]["B"]["initial"] for i in persons),
        max_energy_residual=max(persons[i][w]["max_energy_residual"] for i in ids for w in WORLDS),
        leak_max_seconds=max(persons[i][w]["leak"] for i in ids for w in WORLDS),
        smm_le_ffm_all=all(persons[i][w]["smm_le_ffm"] for i in ids for w in WORLDS),
        T_min=min(persons[i][w]["T_min"] for i in ids for w in WORLDS))
    return agg


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "demo"
    t0 = time.time()
    sym, beh = fe.r6c4_reference("main", "E")
    persons, fails = collections.OrderedDict(), collections.Counter()
    if src == "knhanes":
        pop, opl, nut = ck._pop("knhanes", 40)
    for i in range(40):
        if src == "knhanes":
            P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
        else:
            if len(persons) >= 10:
                break
            P, info = c2.setup(i, sym, beh, n=40)
        if P is None:
            fails[str(info.get("failure"))] += 1
            continue
        persons[i] = run_person(P, i, sym, beh, info)
    agg = aggregate(persons)
    agg.update(source=src, reference=beh.model_label, setup_failures=dict(fails), seconds=round(time.time() - t0, 1), seed=SEED,
               note="technical pilot under literature-synthesis parameters with rule-based mock Analytics / Guidance; not an effect of FitGraph on users")
    if src == "demo":
        agg["persons_detail"] = {str(i): {w: {k: v for k, v in r[w].items() if k not in ("traj_hash",)} for w in WORLDS} | dict(sex=r["sex"], age=r["age"], n0=r["n0"], lifts_done=r["lifts_done"])
                                 for i, r in persons.items()}
        agg["traj_hashes"] = {str(i): {w: r[w]["traj_hash"] for w in WORLDS} for i, r in persons.items()}
        path = os.path.join(CAL, "fg_r6c_final_pilot_demo.json")
    else:
        agg["traj_hashes"] = {str(i): {w: r[w]["traj_hash"] for w in WORLDS} for i, r in persons.items()}
        path = os.path.join(LOCAL, "fg_r6c_final_pilot_knhanes.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(src, agg["completed"], agg["checks"], agg["seconds"])


if __name__ == "__main__":
    main()
