"""FG-RESET-001-R6-C checks and technical pilot (docs/fg_reset_001_r6c_prereg.md sections 4.3, 4.4, 5).

  py -3.13 src/fg_r6c_checks.py equiv             S2 / S1 unchanged: bitwise against calibration/fg_r6_refactor_baseline.json
                                                  (new fields at their defaults excluded) -> calibration/fg_r6c_equivalence.json
  py -3.13 src/fg_r6c_checks.py knhanes-equiv     same on local KNHANES (PASS / FAIL only, local file)
  py -3.13 src/fg_r6c_checks.py c3 demo|knhanes   initial joint distribution before / after C3 (2000 persons; KNHANES local, aggregates)
  py -3.13 src/fg_r6c_checks.py nexec             executed sessions per week by n0 (behaviour path, 2000 demo persons, 52 weeks)
  py -3.13 src/fg_r6c_checks.py integrity         null B = A, tolerance rerun, energy / state / leak / units / probabilities
  py -3.13 src/fg_r6c_checks.py pilot             demo 10 persons x worlds 0 / A / B x (S2, C1, C2, C3, R6-C), 364 days
  py -3.13 src/fg_r6c_checks.py pilot-knhanes     local KNHANES 40 persons (aggregates only)
No LLM call (mock Guidance, test-only), no parameter change, no main experiment. KNHANES rows never leave the machine.
"""
from __future__ import annotations

import collections
import dataclasses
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
import p3_005_params as pp  # noqa: E402

ROOT = fe.ROOT
CAL = os.path.join(ROOT, "calibration")
LOCAL = os.path.join(ROOT, "results", "fg_reset")
SEED = fc.SEED
OUTS = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift")
VARIANTS = {"S2": None, "C1": dict(c1=True, c2=False, c3=False), "C2": dict(c1=False, c2=True, c3=False),
            "C3": dict(c1=False, c2=False, c3=True), "R6C": dict(c1=True, c2=True, c3=True)}
NEW_INFO = ("p_exec", "p_exec_redrawn", "pal_status", "n_plan_mean")


def _J(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    raise TypeError(type(o))


def _dump(o, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1, default=_J, ensure_ascii=False)


def _stats(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return dict(n=0)
    a = np.array(v, float)
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None, min=float(a.min()),
                q05=float(np.quantile(a, 0.05)), q25=float(np.quantile(a, 0.25)), median=float(np.median(a)),
                q75=float(np.quantile(a, 0.75)), q95=float(np.quantile(a, 0.95)), max=float(a.max()))


def ref(name):
    return fe.s2_reference() if VARIANTS[name] is None else fe.r6c_reference(**VARIANTS[name])


# ------------------------------------------------------------------ 5.1 old references unchanged
DEFAULTS = {"PersonTraits": dict(p_exec_redrawn=False), "BehaviourParamsV2": dict(c3_initial_constraint=False),
            "WeekPlan": dict(load_fixed={}, protein_bw=None)}


def equivalence(source="demo") -> dict:
    """Bitwise comparison with the R6-M baseline. The only exclusions: fields added by R6-C when they hold their default
    (a non-default value is NOT excluded and shows up as a difference), the four set-up info keys added by R6-C when the
    person has the existing independent PAL draw, and the new manifest key load_trace (checked separately: S2 never logs
    'guidance_fixed')."""
    import fg_r6_equivalence as eq
    orig = eq.canon
    excluded = collections.Counter()

    def canon(o):
        if dataclasses.is_dataclass(o) and not isinstance(o, type) and type(o).__name__ in DEFAULTS:
            d = DEFAULTS[type(o).__name__]
            keep = {}
            for f in dataclasses.fields(o):
                v = getattr(o, f.name)
                if f.name in d and v == d[f.name]:
                    excluded[f"{type(o).__name__}.{f.name}"] += 1
                    continue
                keep[f.name] = canon(v)
            return {"__dc__": type(o).__name__, **keep}
        if isinstance(o, dict) and o.get("pal_status") == "independent" and not o.get("p_exec_redrawn"):
            excluded["setup_info_new_keys"] += 1
            return orig({k: v for k, v in o.items() if k not in NEW_INFO})
        return orig(o)
    eq.canon = canon
    fixed_seen = []
    orig_run = eq.run_one

    def run_one(P, i, world, sym, beh):
        R = fe.simulate_world(P, i, world, sym, beh, SEED, days=fe.DAYS, keep_events=False)
        fixed_seen.append(sum(1 for t in R["load_trace"] if t[3] == "guidance_fixed"))
        out = orig_run(P, i, world, sym, beh)
        out.pop("out:load_trace", None)
        return out
    eq.run_one = run_one
    try:
        if source == "demo":
            base = json.load(open(eq.OUT_BASE))
        else:
            base = json.load(open(eq.OUT_KN.format("baseline")))
        r = eq.capture(source)
        c = eq.compare(base, r)
    finally:
        eq.canon, eq.run_one = orig, orig_run
    return dict(source=source, baseline_head=base.get("code_head"), compared_head=r["code_head"],
                criterion="bitwise (canonical repr / bytes); R6-C fields at their defaults excluded", excluded_counts=dict(excluded),
                guidance_fixed_in_S2_S1_runs=int(sum(fixed_seen)), persons_compared=c["persons_compared"], runs_compared=c["runs_compared"],
                differences=c["differences"][:50], n_differences=len(c["differences"]), equal=c["equal"], seconds=r["seconds"])


# ------------------------------------------------------------------ 4.3 initial joint distribution before / after C3
def _pop(source, n):
    if source == "knhanes":
        import fg_s3_population as kp
        pop, nut = kp.knhanes_population(n, SEED)
        return pop, json.load(open(fe.OPL))["fits"], nut
    return fc.population(n)


def _age_band(a):
    return "18-29" if a < 30 else "30-39" if a < 40 else "40-49" if a < 50 else "50-64"


def c3_distribution(source="demo", n=2000) -> dict:
    pop, opl, nut = _pop(source, n)
    out = {}
    per = {}
    for name in ("S2", "C3"):
        sym, beh = ref(name)
        rows, fails = [], collections.Counter()
        for i in range(n):
            try:
                P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            except Exception as e:                                   # reported, never hidden
                fails[f"exception:{type(e).__name__}"] += 1
                continue
            if P is None:
                fails[str(info.get("failure"))] += 1
                continue
            tr = P["traits"]
            rows.append(dict(i=i, sex=tr.sex, age=tr.age, band=_age_band(tr.age), n0=tr.n0, p0=tr.p_exec, red=tr.p_exec_redrawn,
                             short=tr.plan_shortfall, nplan=tr.n_plan_mean, pal=info["pal_total"], pal_status=info.get("pal_status"),
                             BW=P["BW0"], FM=info["F0"], SMM=P["M0"], dbase=P["delta_base"], Eex=P["E_ex_ref"]))
        per[name] = rows
        n0s = sorted({r["n0"] for r in rows})
        out[name] = dict(
            persons=len(rows), failures=dict(fails), failure_rate=1 - len(rows) / n,
            sex=dict(collections.Counter(r["sex"] for r in rows)), age_band=dict(collections.Counter(r["band"] for r in rows)),
            n0=dict(collections.Counter(r["n0"] for r in rows)), age=_stats([r["age"] for r in rows]),
            BW=_stats([r["BW"] for r in rows]), FM=_stats([r["FM"] for r in rows]), SMM=_stats([r["SMM"] for r in rows]),
            p0=_stats([r["p0"] for r in rows]), pal_total=_stats([r["pal"] for r in rows]),
            p0_by_n0={k: _stats([r["p0"] for r in rows if r["n0"] == k]) for k in n0s},
            share_p0_below_n0_over_7_by_n0={k: float(np.mean([r["p0"] < k / 7.0 for r in rows if r["n0"] == k])) for k in n0s},
            planned_days_mean_by_n0={k: float(np.mean([min(7.0, r["nplan"]) for r in rows if r["n0"] == k])) for k in n0s},
            expected_executed_by_n0={k: float(np.mean([min(7.0, r["nplan"]) * r["p0"] for r in rows if r["n0"] == k])) for k in n0s},
            pal_by_sex_band={f"{s}|{b}": _stats([r["pal"] for r in rows if r["sex"] == s and r["band"] == b])
                             for s in ("M", "F") for b in ("18-29", "30-39", "40-49", "50-64")},
            p0_redrawn=sum(r["red"] for r in rows), pal_status=dict(collections.Counter(r["pal_status"] for r in rows)),
            violations=dict(p0_below_n0_over_7=sum(r["p0"] < r["n0"] / 7.0 - 1e-12 for r in rows),
                            delta_base_negative=sum(r["dbase"] < -1e-9 for r in rows), n_plan_above_7=sum(r["nplan"] > 7 + 1e-9 for r in rows)),
            corr_n0_p0=float(np.corrcoef([r["n0"] for r in rows], [r["p0"] for r in rows])[0, 1]))
    a, b = {r["i"]: r for r in per["S2"]}, {r["i"]: r for r in per["C3"]}
    both = sorted(set(a) & set(b))
    out["paired"] = dict(persons_in_both=len(both), only_S2=len(set(a) - set(b)), only_C3=len(set(b) - set(a)),
                         core_traits_identical=all(all(a[i][k] == b[i][k] for k in ("sex", "age", "n0", "BW", "FM", "SMM")) for i in both),
                         p0_changed=sum(a[i]["p0"] != b[i]["p0"] for i in both), pal_changed=sum(a[i]["pal"] != b[i]["pal"] for i in both),
                         p0_unchanged_when_feasible=all(a[i]["p0"] == b[i]["p0"] for i in both if a[i]["p0"] >= a[i]["n0"] / 7.0))
    out["note"] = ("Conditional draw that keeps the core traits: P0(core) x P(p0 | n0, Omega1) x P(PAL | sex, age, E_ex,ref, Omega2); "
                   "not the full conditional P0(. | Omega)")
    return dict(source=source, n=n, **out)


# ------------------------------------------------------------------ 4.4 executed sessions per n0 (behaviour path only)
def nexec(n=2000, weeks=52) -> dict:
    """World-0 sessions from the engine's own functions (base_plan + the M05 execution draw); no physiology is needed because
    world-0 sessions do not depend on the state. Same CRN keys as M05."""
    pop, opl, nut = fc.population(n)
    res = {}
    for name in ("S2", "C3"):
        sym, beh = ref(name)
        by = collections.defaultdict(list)
        for i in range(n):
            P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            if P is None:
                continue
            tr, bp, crn = P["traits"], P["bp"], bv.CRN(SEED, i)
            k = 0
            for w in range(weeks):
                plan = bv.base_plan(tr, w, crn, bp)
                for wd in plan.train_days:
                    k += crn.u("exec", w * 7 + wd) < bv.p_exec_week(tr, plan)
            by[tr.n0].append(k / weeks)
        res[name] = {str(k): dict(n=len(v), mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))), target_n0=k,
                                  within_2se=abs(float(np.mean(v)) - k) <= 2 * float(np.std(v, ddof=1) / np.sqrt(len(v))))
                     for k, v in sorted(by.items())}
    return dict(n=n, weeks=weeks, by_n0=res)


# ------------------------------------------------------------------ 5 integrity
def integrity(n=8, days=fe.DAYS) -> dict:
    from unittest import mock
    from fgm import m04_guidance as m04
    sym, beh = ref("R6C")
    out = dict(null=[], rtol=[], domain=[])
    k = 0
    for i in range(40):
        P, info = c2.setup(i, sym, beh, n=40)
        if P is None:
            continue
        k += 1
        if k > n:
            break
        RA = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days)
        RBn = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, guidance_fn=lambda *a: [])

        def decide0(item, week, crn, beh_):
            return dict(item_id=item["item_id"], D="reject", J=0.0, plan_changed=False, start_weekday=None)
        with mock.patch.object(m04, "decide", decide0):
            RB0 = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days)
        R0 = fe.simulate_world(P, i, "0", sym, beh, SEED, days=days)
        RB = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days)
        out["null"].append(dict(idx=i, B_no_items_eq_A=RA["traj_hash"] == RBn["traj_hash"] and RA["events"] == RBn["events"],
                                B_all_J0_eq_A=RA["traj_hash"] == RB0["traj_hash"] and RA["events"] == RB0["events"],
                                J0_decisions=len(RB0["decisions"]), x0_same=bool(np.array_equal(R0["traj"][0], RB["traj"][0]))))
        if k <= 4:
            RBl = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, rtol=1e-7, atol=1e-9)
            out["rtol"].append(dict(idx=i, max_rel_diff={o: abs(RBl["outcomes"][o] - RB["outcomes"][o]) / max(1e-12, abs(RB["outcomes"][o]))
                                                         for o in OUTS}))
        for w, R in (("0", R0), ("A", RA), ("B", RB)):
            tr = R["traj"]
            ul = R["u_log"]
            unit_ok = all(set(u) >= {"EI", "CI", "E_ex", "g", "gM", "fP"} for u in ul)
            macro = max(abs(u["E_macro_kcal"] - (4 * u["P_g"] + 4 * u["C_g"] + 9 * u["F_g"])) for u in ul)
            out["domain"].append(dict(idx=i, world=w, status=R["status"], failure=R["diag"]["failure"],
                                      max_energy_residual=R["diag"]["max_energy_residual"], gap_err_max_kcal=R["diag"]["gap_err_max_kcal"],
                                      smm_le_ffm=R["diag"]["smm_le_ffm"], finite=bool(np.all(np.isfinite(tr))),
                                      min_state=float(np.min(tr[:, :fp.N_STATE])), leak_max_seconds=R["leak_max_seconds"],
                                      macro_identity_max_kcal=macro, u_keys_ok=unit_ok,
                                      fixed_load_sessions=sum(1 for t in R["load_trace"] if t[3] == "guidance_fixed"),
                                      J_in_0_1=all(0.0 <= d["J"] <= 1.0 for d in R["decisions"])))
    out["summary"] = dict(
        null_all=all(d["B_no_items_eq_A"] and d["B_all_J0_eq_A"] for d in out["null"]),
        x0_same_all=all(d["x0_same"] for d in out["null"]),
        all_completed=all(d["status"] == "completed" for d in out["domain"]),
        max_energy_residual=max(d["max_energy_residual"] for d in out["domain"]),
        smm_le_ffm_all=all(d["smm_le_ffm"] for d in out["domain"]), finite_all=all(d["finite"] for d in out["domain"]),
        leak_max=max(d["leak_max_seconds"] for d in out["domain"]), macro_identity_max_kcal=max(d["macro_identity_max_kcal"] for d in out["domain"]),
        J_valid=all(d["J_in_0_1"] for d in out["domain"]),
        rtol_max_rel_diff=max(max(d["max_rel_diff"].values()) for d in out["rtol"]) if out["rtol"] else None)
    return out


# ------------------------------------------------------------------ 5.13 pilot
def _summ(R, P):
    rows = R["event_rows"] or []
    days = R["days_completed"]
    weeks = days / 7.0
    x0 = fp.outcomes(P["model"], P["x0"])
    meals = [r for r in rows if r["table"] == "Meal"]
    sets = [r for r in rows if r["table"] == "WorkoutSet" and r["set_type"] == "working" and r["reps"] > 0]
    c1 = collections.Counter(d["c1"]["status"] for d in R["decisions"] if "c1" in d)
    pb = collections.Counter(d.get("bw_basis") for d in R["decisions"] if d["target_var"] == "protein_g_per_kg")
    return dict(status=R["status"], failure=R["diag"]["failure"], change={k: R["outcomes"][k] - x0[k] for k in OUTS},
                sessions_per_week=sum(1 for r in rows if r["table"] == "WorkoutSession") / weeks, sets_per_week=len(sets) / weeks,
                intake_kcal=sum(r["energy_kcal"] for r in meals) / days, protein_g=sum(r["protein_g"] for r in meals) / days,
                items=len(R["decisions"]), items_J=sum(d["J"] > 0 for d in R["decisions"]), c1_status=dict(c1),
                protein_basis=dict(pb), fixed_load_sessions=sum(1 for t in R["load_trace"] if t[3] == "guidance_fixed"),
                max_energy_residual=R["diag"]["max_energy_residual"], leak=R["leak_max_seconds"], traj_hash=R["traj_hash"])


def pilot(source="demo", n_persons=10, n_try=40, variants=tuple(VARIANTS)) -> dict:
    t0 = time.time()
    VAR = {v: VARIANTS[v] for v in variants}
    if source == "knhanes":
        pop, opl, nut = _pop("knhanes", n_try)
    persons = collections.OrderedDict()
    setup_fail = {v: collections.Counter() for v in VAR}
    for v in VAR:
        sym, beh = ref(v)
        for i in range(n_try):
            if source == "knhanes":
                P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            else:
                P, info = c2.setup(i, sym, beh, n=n_try)
            if P is None:
                setup_fail[v][str(info.get("failure"))] += 1
                continue
            if source == "demo" and i not in persons and len(persons) >= n_persons and v == "S2":
                continue
            if source == "demo" and v != "S2" and i not in persons:
                continue
            persons.setdefault(i, {})[v] = {w: _summ(fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS, keep_events=True), P)
                                            for w in ("0", "A", "B")}
    done = [i for i, r in persons.items() if all(v in r for v in VAR)
            and all(r[v][w]["status"] == "completed" for v in VAR for w in ("0", "A", "B"))]
    agg = dict(source=source, persons_tried=n_try, setup_failures={v: dict(c) for v, c in setup_fail.items()},
               persons_run=len(persons), completed_all_variants=len(done),
               only_in_some_variants=[i for i, r in persons.items() if not all(v in r for v in VAR)] if source == "demo"
               else len([i for i, r in persons.items() if not all(v in r for v in VAR)]))
    for v in VAR:
        agg[v] = {}
        for w in ("0", "A", "B"):
            agg[v][w] = dict(change={k: _stats([persons[i][v][w]["change"][k] for i in done]) for k in OUTS},
                             sessions_per_week=_stats([persons[i][v][w]["sessions_per_week"] for i in done]),
                             sets_per_week=_stats([persons[i][v][w]["sets_per_week"] for i in done]),
                             intake_kcal=_stats([persons[i][v][w]["intake_kcal"] for i in done]),
                             protein_g=_stats([persons[i][v][w]["protein_g"] for i in done]),
                             max_energy_residual=max((persons[i][v][w]["max_energy_residual"] for i in done), default=None),
                             leak=max((persons[i][v][w]["leak"] for i in done), default=None))
        agg[v]["B_minus_A"] = {k: _stats([persons[i][v]["B"]["change"][k] - persons[i][v]["A"]["change"][k] for i in done]) for k in OUTS}
        agg[v]["A_minus_0"] = {k: _stats([persons[i][v]["A"]["change"][k] - persons[i][v]["0"]["change"][k] for i in done]) for k in OUTS}
        agg[v]["B_items"] = dict(items=sum(persons[i][v]["B"]["items"] for i in done), J_pos=sum(persons[i][v]["B"]["items_J"] for i in done),
                                 c1_status=dict(sum((collections.Counter(persons[i][v]["B"]["c1_status"]) for i in done), collections.Counter())),
                                 protein_basis=dict(sum((collections.Counter({str(k): c for k, c in persons[i][v]["B"]["protein_basis"].items()})
                                                         for i in done), collections.Counter())),
                                 fixed_load_sessions=sum(persons[i][v]["B"]["fixed_load_sessions"] for i in done))
    # which worlds a switch changes (trajectory hash equal to S2 per person and world)
    agg["equal_to_S2"] = {v: {w: sum(persons[i][v][w]["traj_hash"] == persons[i]["S2"][w]["traj_hash"] for i in done) for w in ("0", "A", "B")}
                          for v in VAR if v != "S2"}
    agg["delta_vs_S2"] = {v: {w: {k: _stats([persons[i][v][w]["change"][k] - persons[i]["S2"][w]["change"][k] for i in done]) for k in OUTS}
                              for w in ("0", "A", "B")} for v in VAR if v != "S2"}
    if source == "demo":
        agg["persons"] = {str(i): {v: {w: {k: x for k, x in r[v][w].items() if k != "traj_hash"} for w in r[v]} for v in r}
                          for i, r in persons.items() if i in done}
    agg["seconds"] = round(time.time() - t0, 1)
    agg["note"] = "technical pilot under literature-synthesis parameters with rule-based mock Guidance; not an effect of FitGraph on users"
    return agg


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "equiv":
        r = equivalence("demo")
        _dump(r, os.path.join(CAL, "fg_r6c_equivalence.json"))
        print("equal" if r["equal"] else "DIFFERENT", r["runs_compared"], "runs", r["n_differences"], "differences", r["excluded_counts"],
              "fixed in S2/S1:", r["guidance_fixed_in_S2_S1_runs"])
    elif cmd == "knhanes-equiv":
        r = equivalence("knhanes")
        _dump(dict(equal=r["equal"], n_differences=r["n_differences"], runs=r["runs_compared"], excluded=r["excluded_counts"]),
              os.path.join(LOCAL, "fg_r6c_equivalence_knhanes.json"))
        print("knhanes", "PASS" if r["equal"] else "FAIL", r["runs_compared"], "runs")
    elif cmd == "c3":
        src = sys.argv[2]
        r = c3_distribution(src, int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
        _dump(r, os.path.join(CAL if src == "demo" else LOCAL, f"fg_r6c_c3_{src}.json"))
        print(src, {k: (r[k]["persons"], r[k]["failures"]) for k in ("S2", "C3")}, r["paired"])
    elif cmd == "nexec":
        r = nexec()
        _dump(r, os.path.join(CAL, "fg_r6c_nexec.json"))
        print(json.dumps(r["by_n0"]))
    elif cmd == "integrity":
        r = integrity()
        _dump(r, os.path.join(CAL, "fg_r6c_integrity.json"))
        print(json.dumps(r["summary"]))
    elif cmd == "pilot":
        r = pilot("demo")
        _dump(r, os.path.join(CAL, "fg_r6c_pilot.json"))
        print("pilot", r["completed_all_variants"], r["seconds"], "s", r["equal_to_S2"])
    elif cmd == "pilot-knhanes":
        r = pilot("knhanes", n_try=40, variants=("S2", "R6C"))
        _dump(r, os.path.join(LOCAL, "fg_r6c_pilot_knhanes.json"))
        print("pilot knhanes", r["completed_all_variants"], r["seconds"], "s", r["equal_to_S2"])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
