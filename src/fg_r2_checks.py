"""FG-RESET-001-R2 checks, connectivity (C1-R2) and the offline technical pilot (docs/fg_reset_001_r2_prereg.md).

  E1     reparameterisation equivalence (R1 form with fixture values vs the R2 form with the mapped values)
  R2REG  regression on the R2 reference: energy identity, J = 0 -> A = B, CRN, integrity, gate
  C1-R2  four levels: structural (function graph, finite differences), conditional response (one person),
         observation (records), population (10 persons)
  PILOT  10 pairs x 364 days, A vs B (mock Guidance, not LLM Guidance), reference + one-at-a-time sensitivity
Population: unrestricted synthetic demo generator (pilot_engine.demo_population) and the synthetic nutrition fixture
(nutrition_joint.demo_params). No restricted data. Output: calibration/fg_r2_checks.json, calibration/fg_r2_pilot.json.
"""
from __future__ import annotations

import collections
import copy
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r2_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_r2_pilot.json")
SEED = fc.SEED
DAYS_C = 56
N_POP_C = 10
N_PAIRS = 10
OUTS = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift")


def setup(i, sym, beh, row_fn=None, n=None):
    pop, opl, nut = fc.population(max(n or (i + 1), 3))
    row = pop.iloc[i].to_dict()
    if row_fn is not None:
        row = row_fn(row)
    return fe.setup_person(row, i, SEED, sym, opl, nut, beh)


# ------------------------------------------------------------------ E1
def e1_equivalence(days: int = 364) -> dict:
    sym1, beh = fc.fixtures()
    P1, info = setup(0, sym1, beh)
    lam_S = 1.0 / float(fp.f_s(sym1.V_ref))
    lam_M = math.exp(-fp.B_RIR_HYP * sym1.RIR_B) / float(fp.f_h(sym1.V_B))
    sym2 = fp.Symbols(form="r2", c_S=[c / lam_S for c in info["c"]], smm_shape=sym1.smm_shape, smm_shape_par=sym1.smm_shape_par / lam_M,
                      k_M=sym1.k_M * lam_M, P_B=sym1.P_B, alpha_P=sym1.alpha_P, fixture_label=sym1.fixture_label)
    P2, _ = setup(0, sym2, beh)
    kw = dict(rtol=1e-11, atol=1e-13)
    out = {}
    for w in ("A", "B"):
        a = fe.simulate_world(P1, 0, w, sym1, beh, SEED, days=days, **kw)["traj"]
        b = fe.simulate_world(P2, 0, w, sym2, beh, SEED, days=days, **kw)["traj"].copy()
        b[:, fp.I_T] *= lam_S
        b[:, fp.I_TM] *= lam_M
        n = min(len(a), len(b))
        rel = np.abs(a[:n] - b[:n]) / np.maximum(np.abs(a[:n]), 1e-6)
        out[w] = dict(max_rel=float(rel.max()), days=n - 1)
    mx = max(v["max_rel"] for v in out.values())
    return dict(by_world=out, lambda_S=lam_S, lambda_M=lam_M, max_rel=mx, pass_=mx <= 1e-8,
                mapping="c_S = c f_s(V_ref); kappa = k_M exp(-b_R RIR_B)/f_h(V_B); c_M = par f_h(V_B) exp(b_R RIR_B); P_cal = P_B")


# ------------------------------------------------------------------ R2 regression
def r2_regression(days: int = 84) -> dict:
    sym, beh = fe.r2_reference()
    P, info = setup(1, sym, beh)
    A = fe.simulate_world(P, 1, "A", sym, beh, SEED, days=days, keep_events=True)
    B = fe.simulate_world(P, 1, "B", sym, beh, SEED, days=days, keep_events=True)
    A2 = fe.simulate_world(P, 1, "A", sym, beh, SEED, days=days, keep_events=True)
    _, beh0 = fe.r2_reference(J_eff_domain={k: 0.0 for k in ("sessions", "sets", "load", "sleep", "caffeine", "energy")})
    B0 = fe.simulate_world(P, 1, "B", sym, beh0, SEED, days=days, keep_events=True)
    r = dict(
        M1_energy_residual=max(A["diag"]["max_energy_residual"], B["diag"]["max_energy_residual"]),
        M2_smm_le_ffm=A["diag"]["smm_le_ffm"] and B["diag"]["smm_le_ffm"],
        B2_J0_equals_A=B0["traj_hash"] == A["traj_hash"] and fc._diff_rows(A, B0) == {},
        B4_crn_repeat=A2["traj_hash"] == A["traj_hash"],
        B3_time_order_leak_s=max(A["leak_max_seconds"], B["leak_max_seconds"]),
        B9_integrity=dict(A=A["integrity"], B=B["integrity"]),
        withheld_items=sum(1 for d in B["decisions"] if d["D"] == "withheld"),
        D_counts=dict(collections.Counter(d["D"] for d in B["decisions"])),
        gate=fe.run_gate(sym, beh),
        model_label=B["provenance"]["model_label"])
    integ = all(v["sessions_executed"] >= 0 and v["set_rows"] == v["sets_planned_executed"] for v in r["B9_integrity"].values())
    r["pass_"] = (r["M1_energy_residual"] < 1e-6 and r["M2_smm_le_ffm"] and r["B2_J0_equals_A"] and r["B4_crn_repeat"]
                  and r["B3_time_order_leak_s"] < 0 and integ and r["gate"]["results_reportable"])
    # gate refuses a required parameter of class 'none' and an unlabelled missing value
    s_bad, b_bad = fe.r2_reference()
    s_bad.status = dict(s_bad.status, kappa="none")
    try:
        fe.run_gate(s_bad, b_bad)
        refused = False
    except fp.Unidentified:
        refused = True
    s_none, _ = fe.r2_reference(c_S=None)
    try:
        fe.run_gate(s_none, b_bad)
        refused2 = False
    except fp.Unidentified:
        refused2 = True
    r["gate_refuses_none"] = refused and refused2
    r["pass_"] = r["pass_"] and r["gate_refuses_none"]
    # kernel keeps E[J] for every decomposition
    ej = {}
    for dec in ("oba", "all_accept", "all_or_none"):
        _, b = fe.r2_reference(decomposition=dec)
        ej[dec] = {d: (None if b.kernel(d)[0] is None else float(b.kernel(d)[0][:2].sum() * b.kernel(d)[1])) for d in b.J_eff_domain}
    r["E_J_by_decomposition"] = ej
    ref = ej["oba"]
    r["E_J_preserved"] = all(abs((v[d] or 0) - (ref[d] or 0)) < 1e-12 for v in ej.values() for d in ref)
    r["pass_"] = r["pass_"] and r["E_J_preserved"]
    return r


# ------------------------------------------------------------------ C1-R2
def structural() -> dict:
    """Level 1: every edge of the function graph is checked by a finite difference of the implemented function."""
    h = 1e-6
    e = {}
    d = lambda f, x: (f(x + h) - f(x - h)) / (2 * h)
    e["sets -> g (strength dose)"] = d(lambda v: float(fp.dose_strength_r2(v)), 6.0)
    e["load -> g (w_L, category step)"] = fp.w_load(0.85) - fp.w_load(0.70)
    e["sets -> g_M"] = d(lambda v: fp.dose_smm_r2(v, 2.0), 3.0)
    e["reps/load (RIR) -> g_M"] = d(lambda r: fp.dose_smm_r2(3.0, r), 2.0)
    e["protein -> f_P"] = d(lambda p: fp.f_protein(p, 0.9, 1.4), 1.2)
    e["protein above P* -> f_P"] = d(lambda p: fp.f_protein(p, 0.9, 1.4), 2.0)
    e["sleep <= 6 h -> A (observation)"] = float(np.max(np.abs(fp.q_sleep(5.0, 7.0, 0.8) - fp.q_sleep(7.0, 7.0, 0.8))))
    e["caffeine -> A bench/squat/deadlift"] = [float(v) for v in fp.q_caf(fp.px.C_STAR_3, 0.0, 80.0)]
    graph = {
        "frequency": ["sets"], "sets": ["g", "g_M", "E_ex"], "load": ["g", "RIR"], "reps": ["RIR", "e1RM_rec"], "RIR": ["g_M"],
        "exercise type": ["sets", "load"], "energy": ["EI"], "carbohydrate": ["CI", "EI"], "fat": ["EI"], "protein": ["f_P", "EI"],
        "sleep": ["A"], "caffeine amount": ["A"], "caffeine time": ["A"],
        "A": ["reps"], "g": ["S"], "g_M": ["H"], "f_P": ["H"], "H": ["SMM", "L", "F"], "EI": ["F", "L", "G", "ECF"], "CI": ["G", "ECF"],
        "E_ex": ["F", "L"], "F": ["W", "FM"], "L": ["W", "SMM"], "G": ["W"], "ECF": ["W"], "S": ["e1RM_latent", "reps"],
    }

    def reach(src):
        seen, st = set(), [src]
        while st:
            n = st.pop()
            for m in graph.get(n, []):
                if m not in seen:
                    seen.add(m)
                    st.append(m)
        return seen
    table = {k: sorted(x for x in reach(k) if x in ("W", "FM", "SMM", "S", "e1RM_rec")) for k in
             ("frequency", "sets", "load", "reps", "exercise type", "energy", "carbohydrate", "fat", "protein", "sleep",
              "caffeine amount", "caffeine time")}
    nonzero = all((abs(v) > 0 if not isinstance(v, list) else all(abs(x) > 0 for x in v)) for k, v in e.items()
                  if k != "protein above P* -> f_P") and abs(e["protein above P* -> f_P"]) == 0
    return dict(edges=e, reachable_outcomes=table, edges_nonzero_where_declared=nonzero,
                note="'reps' reaches S only when a performed-reps change moves the recorded RIR / load progression (conditional)")


def _probe_beh():
    return fe.r2_reference(J_eff_domain={k: 1.0 for k in ("sessions", "sets", "load", "sleep", "caffeine", "energy", "probe")},
                           decomposition="all_accept")


def probe_runs(i: int, sym, beh) -> dict:
    """Levels 2-3 for one person: R1 probes (fg_reset_checks) with the R2 reference."""
    P, info = setup(i, sym, beh, n=N_POP_C)
    if P is None:
        return dict(error=info.get("failure"))
    out = dict(behaviour_probes={}, initial_probes={}, lifts=list(P["traits"].lifts_done))
    base_B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=DAYS_C, guidance_fn=lambda *a: [], keep_events=True)
    for name, items in fc.BEHAVIOUR_PROBES.items():
        once = name in fc.ONE_WEEK_PROBES
        try:
            r = fe.simulate_world(P, i, "B", sym, beh, SEED, days=DAYS_C, keep_events=True,
                                  guidance_fn=lambda I, st, now, wk, ps, its=items, once=once: copy.deepcopy(
                                      [dict(it, item_id=f"{it['item_id']}-w{wk}") for it in its] if (wk == 1 or not once) else []))
            out["behaviour_probes"][name] = dict(fc._trace(base_B, r), dO={k: r["outcomes"][k] - base_B["outcomes"][k] for k in OUTS})
        except Exception as e:
            out["behaviour_probes"][name] = dict(error=f"{type(e).__name__}: {e}"[:200])
    base_A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=DAYS_C, keep_events=True)
    for name, fn in fc.INITIAL_PROBES.items():
        try:
            Pp, _ = setup(i, sym, beh, row_fn=fn, n=N_POP_C)
            if Pp is None:
                raise RuntimeError("setup failed")
            r = fe.simulate_world(Pp, i, "A", sym, beh, SEED, days=DAYS_C, keep_events=True)
            out["initial_probes"][name] = dict(fc._trace(base_A, r), dO={k: r["outcomes"][k] - base_A["outcomes"][k] for k in OUTS})
        except Exception as e:
            out["initial_probes"][name] = dict(error=f"{type(e).__name__}: {e}"[:200])
    return out


def connectivity_r2() -> dict:
    sym, _ = fe.r2_reference()
    _, beh = _probe_beh()
    one = probe_runs(0, sym, beh)
    pop = {i: probe_runs(i, sym, beh) for i in range(N_POP_C)}
    rows = {}
    r1_bad = set()
    r1 = json.load(open(os.path.join(ROOT, "calibration", "fg_r1_c1_mismatches.json")))
    for d in r1["disagreements"]:
        if len(d) == 4:
            r1_bad.add((d[0], d[1], d[2]))
    for grp, decl in (("initial_probes", fc.DECLARED_INITIAL), ("behaviour_probes", fc.DECLARED_BEHAVIOUR)):
        for name, cls in decl.items():
            for o, c in zip(fc.OUT_C, cls.split()):
                def seen(t):
                    if not t or "error" in t:
                        return None
                    if o.startswith("e1RM_"):
                        return o[5:] in t["e1rm_record"]
                    return o in t["outcome"]

                def obs(t):
                    if not t or "error" in t:
                        return None
                    if o.startswith("e1RM_"):
                        return o[5:] in t["e1rm_record"]
                    return "BodyMeasurement" in t["record"] if o in ("W", "FM", "SMM") else None
                lvl2 = seen(one[grp].get(name))
                vals = [seen(pop[i][grp].get(name)) for i in pop if "error" not in pop[i]]
                vals = [v for v in vals if v is not None]
                eff = []
                for i in pop:
                    t = pop[i].get(grp, {}).get(name)
                    if t and "error" not in t and o in t.get("dO", {}):
                        eff.append(t["dO"][o])
                rows[f"{grp}:{name}:{o}"] = dict(
                    declared=c, R1_mismatch=(grp, name, o) in r1_bad, level2_person0=lvl2, level3_observed_person0=obs(one[grp].get(name)),
                    level4_share_transmitted=(sum(vals) / len(vals)) if vals else None, level4_n=len(vals),
                    level4_mean=float(np.mean(eff)) if eff else None, level4_sd=float(np.std(eff, ddof=1)) if len(eff) > 1 else None)
    n_r1 = sum(1 for v in rows.values() if v["R1_mismatch"])
    declN_transmitted = [k for k, v in rows.items() if v["declared"] == "N" and (v["level4_share_transmitted"] or 0) > 0]
    declDI_never = [k for k, v in rows.items() if v["declared"] in ("D", "I") and v["level4_share_transmitted"] == 0]
    r1_resolved_pop = [k for k, v in rows.items() if v["R1_mismatch"] and (v["level4_share_transmitted"] or 0) > 0]
    return dict(rows=rows, n_R1_mismatches_preserved=n_r1, declared_N_transmitted=declN_transmitted,
                declared_DI_never_transmitted_in_population=declDI_never, R1_mismatches_transmitted_in_population=r1_resolved_pop,
                structural=structural(), days=DAYS_C, n_persons=N_POP_C,
                note="probes are engineering perturbations (R1 values); level 4 sizes are for 56 days and the demo population")


# ------------------------------------------------------------------ pilot
def _pair(i, sym, beh, days=fe.DAYS):
    P, info = setup(i, sym, beh, n=40)
    if P is None:
        return None, info
    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days)
    B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days)
    d = {k: B["outcomes"][k] - A["outcomes"][k] for k in OUTS}
    e1 = {}
    for l in fp.LIFTS:
        a, b = A["primary_e1rm"][l], B["primary_e1rm"][l]
        e1[l] = dict(A=a["value"], B=b["value"], status_A=a["status"], status_B=b["status"],
                     diff=(b["value"] - a["value"]) if (a["value"] is not None and b["value"] is not None) else None)
    return dict(idx=i, pid=P["pid"], sex=info["sex"], age=info["age"], lifts=list(P["traits"].lifts_done), status=(A["status"], B["status"]),
                A_final={k: A["outcomes"][k] for k in OUTS}, A_change={k: A["outcomes"][k] - _x0_out(P)[k] for k in OUTS},
                diff_latent=d, e1rm=e1, D_counts=dict(collections.Counter(x["D"] for x in B["decisions"])),
                adherence=dict(collections.Counter(x.get("category", x["status"]) for x in B["item_evaluations"]))), info


def _x0_out(P):
    return fp.outcomes(P["model"], P["x0"])


def pilot_scenario(sym, beh, days=fe.DAYS):
    pairs, fails, i = [], [], 0
    while len(pairs) < N_PAIRS and i < 40:
        r, info = _pair(i, sym, beh, days)
        if r is None:
            fails.append(dict(idx=i, failure=info.get("failure")))
        else:
            pairs.append(r)
        i += 1
    summ = {}
    for k in OUTS:
        v = np.array([p["diff_latent"][k] for p in pairs])
        summ[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()))
    for l in fp.LIFTS:
        v = [p["e1rm"][l]["diff"] for p in pairs if p["e1rm"][l]["diff"] is not None]
        summ[f"e1RM_{l}"] = dict(n_evaluable=len(v), mean=float(np.mean(v)) if v else None, sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                 status_counts=dict(collections.Counter(f"{p['e1rm'][l]['status_A']}/{p['e1rm'][l]['status_B']}" for p in pairs)))
    chg = {k: dict(mean=float(np.mean([p["A_change"][k] for p in pairs])), sd=float(np.std([p["A_change"][k] for p in pairs], ddof=1))) for k in OUTS}
    return dict(pairs=pairs, setup_failures=fails, summary_B_minus_A=summ, A_world_52wk_change=chg)


def sensitivity_set() -> dict:
    est = json.load(open(fe.R2_EST))
    ref = est["reference"]
    ends = est["smm_level"]["c_M_ci_ends"]
    J_s = fe.r2_reference()[1].J_eff_domain["sessions"]
    sel = est["pi0"]["rir_target"]["range_int"]
    return {
        "c_S profile lo": dict(c_S=ref["c_S"]["ci_profile"][0]), "c_S profile hi": dict(c_S=ref["c_S"]["ci_profile"][1]),
        "c_S cluster lo": dict(c_S=ref["c_S"]["ci_cluster"][0]), "c_S cluster hi": dict(c_S=ref["c_S"]["ci_cluster"][1]),
        "c_S untrained": dict(c_S=ref["c_S"]["scenarios"]["untrained"]), "c_S trained": dict(c_S=ref["c_S"]["scenarios"]["trained"]),
        "kappa Benito lo": dict(k_M=ref["kappa"]["ci_benito"][0]), "kappa Benito hi": dict(k_M=ref["kappa"]["ci_benito"][1]),
        "c_M lo (kappa, alpha refit)": dict(smm_shape_par=ends["lo"]["c_M"], k_M=ends["lo"]["kappa"], alpha_P=ends["lo"]["alpha_P"]),
        "c_M hi (kappa, alpha refit)": dict(smm_shape_par=ends["hi"]["c_M"], k_M=ends["hi"]["kappa"], alpha_P=ends["hi"]["alpha_P"]),
        "alpha_P lo": dict(alpha_P=ref["alpha_P"]["ci"][0]), "alpha_P hi": dict(alpha_P=ref["alpha_P"]["ci"][1]),
        "D all_accept": dict(decomposition="all_accept"), "D all_or_none": dict(decomposition="all_or_none"),
        "nutrition J_eff transfer (sessions value)": dict(J_eff_domain=dict(fe.r2_reference()[1].J_eff_domain, energy=J_s)),
        f"RIR target {sel[0]}": dict(rir_target=sel[0]), f"RIR target {sel[1]}": dict(rir_target=sel[1]),
    }


def pilot() -> dict:
    t0 = time.time()
    sym, beh = fe.r2_reference()
    out = dict(label=fe.R2_LABEL, guidance="mock_test_only (existing rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS, gate=fe.run_gate(sym, beh))
    out["reference"] = pilot_scenario(sym, beh)
    out["sensitivity"] = {}
    for name, over in sensitivity_set().items():
        s, b = fe.r2_reference(**over)
        r = pilot_scenario(s, b)
        out["sensitivity"][name] = dict(override={k: (v if not isinstance(v, dict) else str(v)) for k, v in over.items()},
                                        summary_B_minus_A=r["summary_B_minus_A"], A_world_52wk_change=r["A_world_52wk_change"],
                                        setup_failures=len(r["setup_failures"]))
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=float)
    return out


def main():
    t0 = time.time()
    res = dict(E1=e1_equivalence(), R2_regression=r2_regression(), C1_R2=connectivity_r2())
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer, np.bool_)) else str(o))
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        p = pilot()
        print(json.dumps(dict(ref=p["reference"]["summary_B_minus_A"], A=p["reference"]["A_world_52wk_change"],
                              fails=p["reference"]["setup_failures"], sec=p["seconds"]), indent=1, default=str))
    else:
        r = main()
        print(json.dumps(dict(E1=r["E1"], REG={k: v for k, v in r["R2_regression"].items() if k not in ("gate",)},
                              C1=dict(n_r1=r["C1_R2"]["n_R1_mismatches_preserved"], N_tx=r["C1_R2"]["declared_N_transmitted"],
                                      DI_never=r["C1_R2"]["declared_DI_never_transmitted_in_population"],
                                      r1_pop=len(r["C1_R2"]["R1_mismatches_transmitted_in_population"]),
                                      struct=r["C1_R2"]["structural"]), sec=r["seconds"]), indent=1, default=str))
