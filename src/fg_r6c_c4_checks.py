"""FG-RESET-001-R6-C C4 in M07: checks and 52-week offline pilot (docs/fg_reset_001_r6c_c4_m07_prereg.md + amendment A1).

  py -3.13 src/fg_r6c_c4_checks.py equiv            S2 / R6-C with the switch off vs (a) the R6-C pilot hashes, (b) the R6-M baseline
  py -3.13 src/fg_r6c_c4_checks.py knhanes-equiv    (b) for KNHANES (local)
  py -3.13 src/fg_r6c_c4_checks.py svcheck          S-V1 / S-V2 (R2 strength checks) per variant, sex x lift, age 30 / 45 / 60
  py -3.13 src/fg_r6c_c4_checks.py integrity        null B = A, CRN, energy, domain, leak, rtol on R6-C4 (P main)
  py -3.13 src/fg_r6c_c4_checks.py pilot            demo 10: R6C, P_main, O_main, P x 4 lambda sensitivities; 0 / A / B, 364 days
  py -3.13 src/fg_r6c_c4_checks.py pilot-knhanes    KNHANES 40 (local): R6C, P_main
  py -3.13 src/fg_r6c_c4_checks.py integrity-e      the integrity checks on R6-C4 E (A2 adopted law)
  py -3.13 src/fg_r6c_c4_checks.py pilot-e          demo 10: R6C, P_main, E_main; 0 / A / B, 364 days
  py -3.13 src/fg_r6c_c4_checks.py pilot-knhanes-e  KNHANES 40 (local): R6C, E_main
Technical checks under literature-synthesis parameters with a rule-based mock Guidance; not an effect of FitGraph on users.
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
OUTS = ck.OUTS
WORLDS = ("0", "A", "B")
VARIANTS = {"R6C": None, "P_main": ("main", "P"), "O_main": ("main", "O"), "P_S1_step30": ("S1_step30", "P"),
            "P_S2_lin40": ("S2_lin40", "P"), "P_size_x0.5": ("size_x0.5", "P"), "P_size_x1.5": ("size_x1.5", "P"),
            "E_main": ("main", "E")}                     # R6-C C4-RCT-A2 adopted law (separate commands, separate outputs)


def ref(v):
    return fe.r6c_reference() if VARIANTS[v] is None else fe.r6c4_reference(*VARIANTS[v])


def _band(a):
    return "18-29" if a < 30 else "30-39" if a < 40 else "40-49" if a < 50 else "50-64"


# ------------------------------------------------------------------ 3.1 old references unchanged
def equiv() -> dict:
    old = json.load(open(os.path.join(CAL, "fg_r6c_pilot.json")))
    # (a) re-run the R6-C pilot persons for S2 and R6C and compare outcomes exactly (the pilot stored outcome changes per run)
    diffs, n = [], 0
    for i_s, rec in old["persons"].items():
        i = int(i_s)
        for v in ("S2", "R6C"):
            sym, beh = ck.ref(v)
            P, _ = c2.setup(i, sym, beh, n=40)
            for w in WORLDS:
                R = fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS, keep_events=True)
                s = ck._summ(R, P)
                n += 1
                o = rec[v][w]
                for k in OUTS:
                    if s["change"][k] != o["change"][k]:
                        diffs.append((i, v, w, k, s["change"][k], o["change"][k]))
                for k in ("sessions_per_week", "sets_per_week", "intake_kcal", "protein_g", "items", "items_J", "fixed_load_sessions"):
                    if s[k] != o[k]:
                        diffs.append((i, v, w, k, s[k], o[k]))
    a = dict(runs=n, n_differences=len(diffs), differences=diffs[:30], equal=not diffs,
             criterion="exact equality of every stored 52-week summary of the R6-C pilot (S2, R6C x 0/A/B)")
    b = ck.equivalence("demo")
    return dict(r6c_pilot_rerun=a, r6m_baseline=b, equal=a["equal"] and b["equal"])


# ------------------------------------------------------------------ amendment A1: S-V1 / S-V2
def svcheck() -> dict:
    import fg_r2_estimate as r2
    d = json.load(open(os.path.join(CAL, "fg_r6c_c4_lambda_b.json")))["results"]
    sym, _ = fe.r6c_reference()
    out = {}
    for key, cell in d.items():
        f = cell["main"]
        for age in (30, 45, 60):
            bt = f["coef"]["ltm"] + f["coef"]["ltmZ"] * (age - 40) / 10
            out[f"{key}|{age}|P"] = r2.strength_checks(sym.c_S, bt)
            out[f"{key}|{age}|O"] = r2.strength_checks(f["c_best"], bt)
    # Pelland consistency (R2 calibrated c_S on Pelland arms given each arm's OPL beta): arm-median S-V1 as in R2, and refits
    ds = r2.strength_data()
    age = ds["age"].fillna(ds["age"].median()).clip(18, 64)
    old = ds.copy()
    ds["beta"] = [(lambda f: f["ltm"] + f["ltmZ"] * (a - 40) / 10)(d[f"{'M' if m else 'F'}_{'bench' if ul == 'upper' else 'squat'}"]["main"]["coef"])
                  for m, ul, a in zip(ds["male"], ds["upper.lower"], age)]
    fo, fn = r2.fit_strength(old), r2.fit_strength(ds)
    fbo, fbn = r2.strength_free_beta(old.copy()), r2.strength_free_beta(ds.copy())
    mo, mn = float(np.median(old["beta"])), float(np.median(ds["beta"]))
    pelland = dict(arms=int(len(ds)), arm_age_mean=float(age.mean()), median_beta_R2=mo, median_beta_tr=mn,
                   c_S_R2=dict(c_S=fo["c_S"], ci=fo["ci"], m2ll=fo["m2ll"]), c_S_refit_beta_tr=dict(c_S=fn["c_S"], ci=fn["ci"], m2ll=fn["m2ll"]),
                   free_scale_R2=dict(c_S=fbo["c_S"], scale=fbo["beta_scale"], m2ll=fbo["m2ll"]),
                   free_scale_beta_tr=dict(c_S=fbn["c_S"], scale=fbn["beta_scale"], m2ll=fbn["m2ll"]),
                   S_V1_arm_median=dict(R2=r2.strength_checks(fo["c_S"], mo), P_keep_c_S=r2.strength_checks(fo["c_S"], mn),
                                        P_refit_c_S=r2.strength_checks(fn["c_S"], mn),
                                        P_free_scale=r2.strength_checks(fbn["c_S"], mn * fbn["beta_scale"])))
    summ = {v: dict(S_V1_pass=sum(r["S_V1"]["passes"] for k, r in out.items() if k.endswith(v)),
                    S_V2_pass=sum(r["S_V2"]["passes"] for k, r in out.items() if k.endswith(v)),
                    n=sum(1 for k in out if k.endswith(v))) for v in ("|P", "|O")}
    return dict(note="fg_r2_estimate.strength_checks(c, beta): 1-year gain at the R2 reference dose (S-V1 window) and the 1 vs 3 sets "
                     "10-week ratio (S-V2 window); lambda is not part of these RCT-scale checks; O ignores delta0 (|delta0| <= 0.012/yr)",
                summary=summ, pelland=pelland, cells=out)


# ------------------------------------------------------------------ 3.4 integrated checks
def integrity(variant="P") -> dict:
    orig = ck.ref
    ck.ref = lambda name: fe.r6c4_reference("main", variant)
    try:
        r = ck.integrity()
    finally:
        ck.ref = orig
    r["reference"] = f"R6-C4 main, variant {variant}"
    return r


# ------------------------------------------------------------------ 3.6 pilot
def _summ(R, P, info):
    s = ck._summ(R, P)
    lifts = set(P["traits"].lifts_done)
    x0 = fp.outcomes(P["model"], P["x0"])
    s["S_rel"] = {l: (R["outcomes"][f"S_{l}"] / x0[f"S_{l}"] - 1.0) if R["status"] == "completed" else None for l in fp.LIFTS}
    s["trained"] = {l: l in lifts for l in fp.LIFTS}
    tr = R["traj"]
    s["decay_days"] = {l: int(sum(1 for d, u in enumerate(R["u_log"]) if u["g"][j] == 0.0 and tr[d, fp.I_T][j] > 0)) for j, l in enumerate(fp.LIFTS)}
    s["age"], s["sex"] = info["age"], info["sex"]
    return s


def pilot(source="demo", variants=tuple(VARIANTS), n_persons=10, n_try=40) -> dict:
    t0 = time.time()
    if source == "knhanes":
        pop, opl, nut = ck._pop("knhanes", n_try)
    persons = collections.OrderedDict()
    setup_fail = {v: collections.Counter() for v in variants}
    run_fail = {v: collections.Counter() for v in variants}
    for v in variants:
        sym, beh = ref(v)
        for i in range(n_try):
            if source == "knhanes":
                P, info = fe.setup_person(pop.iloc[i].to_dict(), i, SEED, sym, opl, nut, beh)
            else:
                P, info = c2.setup(i, sym, beh, n=n_try)
            if P is None:
                setup_fail[v][str(info.get("failure"))] += 1
                continue
            if source == "demo" and v == "R6C" and len(persons) >= n_persons:
                continue
            if source == "demo" and v != "R6C" and i not in persons:
                continue
            rec = {}
            for w in WORLDS:
                R = fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS, keep_events=True)
                rec[w] = _summ(R, P, info)
                if R["status"] != "completed":
                    run_fail[v][str(R["diag"]["failure"])[:60]] += 1
            persons.setdefault(i, {})[v] = rec
    done = [i for i, r in persons.items() if all(v in r for v in variants) and all(r[v][w]["status"] == "completed" for v in variants for w in WORLDS)]
    agg = dict(source=source, persons_tried=n_try, persons_run=len(persons), completed_all_variants=len(done),
               setup_failures={v: dict(c) for v, c in setup_fail.items()}, run_failures={v: dict(c) for v, c in run_fail.items()})
    for v in variants:
        a = {}
        for w in WORLDS:
            a[w] = dict(change={k: ck._stats([persons[i][v][w]["change"][k] for i in done]) for k in OUTS},
                        sessions_per_week=ck._stats([persons[i][v][w]["sessions_per_week"] for i in done]),
                        sets_per_week=ck._stats([persons[i][v][w]["sets_per_week"] for i in done]),
                        intake_kcal=ck._stats([persons[i][v][w]["intake_kcal"] for i in done]),
                        protein_g=ck._stats([persons[i][v][w]["protein_g"] for i in done]),
                        max_energy_residual=max((persons[i][v][w]["max_energy_residual"] for i in done), default=None),
                        leak=max((persons[i][v][w]["leak"] for i in done), default=None))
            by = collections.defaultdict(list)
            for i in done:
                r = persons[i][v][w]
                for l in fp.LIFTS:
                    by[f"{_band(r['age'])}|{'trained' if r['trained'][l] else 'untrained'}"].append(r["S_rel"][l])
            a[w]["S_rel_by_band"] = {k: ck._stats(x) for k, x in sorted(by.items())}
            a[w]["decay_days_mean"] = float(np.mean([sum(persons[i][v][w]["decay_days"].values()) for i in done])) if done else None
        a["B_minus_A"] = {k: ck._stats([persons[i][v]["B"]["change"][k] - persons[i][v]["A"]["change"][k] for i in done]) for k in OUTS}
        a["A_minus_0"] = {k: ck._stats([persons[i][v]["A"]["change"][k] - persons[i][v]["0"]["change"][k] for i in done]) for k in OUTS}
        agg[v] = a
    agg["delta_vs_R6C"] = {v: {w: {k: ck._stats([persons[i][v][w]["change"][k] - persons[i]["R6C"][w]["change"][k] for i in done]) for k in OUTS}
                               for w in WORLDS} for v in variants if v != "R6C"}
    if source == "demo":
        agg["persons"] = {str(i): {v: {w: {k: x for k, x in r[v][w].items() if k != "traj_hash"} for w in r[v]} for v in r}
                          for i, r in persons.items() if i in done}
    agg["seconds"] = round(time.time() - t0, 1)
    agg["note"] = "technical pilot under literature-synthesis parameters with rule-based mock Guidance; not an effect of FitGraph on users"
    return agg


def _save(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "equiv":
        r = equiv()
        _save(r, os.path.join(CAL, "fg_r6c_c4_equivalence.json"))
        print("equal", r["equal"], r["r6c_pilot_rerun"]["runs"], r["r6c_pilot_rerun"]["n_differences"], r["r6m_baseline"]["n_differences"])
    elif cmd == "knhanes-equiv":
        r = ck.equivalence("knhanes")
        _save(r, os.path.join(LOCAL, "fg_r6c_c4_equivalence_knhanes.json"))
        print("knhanes", "PASS" if r["equal"] else "FAIL", r["runs_compared"])
    elif cmd == "svcheck":
        r = svcheck()
        _save(r, os.path.join(CAL, "fg_r6c_c4_svcheck.json"))
        print(r["summary"])
    elif cmd == "integrity":
        r = integrity()
        _save(r, os.path.join(CAL, "fg_r6c_c4_integrity.json"))
        print(r["summary"])
    elif cmd == "integrity-e":
        r = integrity("E")
        _save(r, os.path.join(CAL, "fg_r6c_c4e_integrity.json"))
        print(r["summary"])
    elif cmd == "pilot-e":
        r = pilot("demo", variants=("R6C", "P_main", "E_main"))
        _save(r, os.path.join(CAL, "fg_r6c_c4e_pilot.json"))
        print("pilot E", r["completed_all_variants"], r["seconds"], r["run_failures"])
    elif cmd == "pilot-knhanes-e":
        r = pilot("knhanes", variants=("R6C", "E_main"))
        _save(r, os.path.join(LOCAL, "fg_r6c_c4e_pilot_knhanes.json"))
        print("pilot knhanes E", r["completed_all_variants"], r["seconds"], r["run_failures"])
    elif cmd == "pilot":
        r = pilot("demo", variants=tuple(v for v in VARIANTS if v != "E_main"))
        _save(r, os.path.join(CAL, "fg_r6c_c4_pilot.json"))
        print("pilot", r["completed_all_variants"], r["seconds"], r["run_failures"])
    elif cmd == "pilot-knhanes":
        r = pilot("knhanes", variants=("R6C", "P_main"))
        _save(r, os.path.join(LOCAL, "fg_r6c_c4_pilot_knhanes.json"))
        print("pilot knhanes", r["completed_all_variants"], r["seconds"], r["run_failures"])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
