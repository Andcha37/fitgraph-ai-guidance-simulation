"""FG-RESET-001-R3 checks, behaviour sample and offline pilot (docs/fg_reset_001_r3_prereg.md sections 2-3).

  REG     R3 regression: energy identity, null A = B, CRN, gate/status, kernel probabilities, bounds
  TRACE   changed paths, traced in code: Guidance item -> plan -> executed records -> physiology input -> state -> outcome
          (energy, protein additive / isocaloric, pi_A rule, per-session selection)
  SAMPLE  behaviour sample (world A, unrestricted demo population): performance, weekly sessions / sets, e1RM evaluability
  PILOT   10 pairs x 364 days, R2 vs R3 reference, one-change-at-a-time attribution, uncertainty set (mock Guidance)
Unrestricted synthetic population only. Outputs: calibration/fg_r3_checks.json, calibration/fg_r3_pilot.json.
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time
from datetime import timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r3_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_r3_pilot.json")
SEED = fc.SEED
OUTS = c2.OUTS


def setup(i, sym, beh, n=40):
    return c2.setup(i, sym, beh, n=n)


def first_ok(sym, beh, start=0):
    i = start
    while True:
        P, info = setup(i, sym, beh)
        if P is not None:
            return i, P
        i += 1


# ------------------------------------------------------------------ REG
def regression() -> dict:
    sym, beh = fe.r3_reference()
    gate = fe.run_gate(sym, beh)
    i, P = first_ok(sym, beh)
    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=84)
    A2 = fe.simulate_world(P, i, "A", sym, beh, SEED, days=84)
    s0, b0 = fe.r3_reference(J_eff_domain={d: 0.0 for d in beh.J_eff_domain})
    B0 = fe.simulate_world(P, i, "B", s0, b0, SEED, days=84)
    A0 = fe.simulate_world(P, i, "A", s0, b0, SEED, days=84)
    kern = {}
    for dec in ("oba", "all_accept", "all_or_none", "oba_later_reject"):
        b = fe.r3_reference(decomposition=dec)[1]
        for d, J in b.J_eff_domain.items():
            pr, Jn = b.kernel(d)
            kern[f"{dec}:{d}"] = dict(sum=float(pr.sum()), EJ=float((pr[0] + pr[1]) * Jn), J_eff=J, ok=bool(abs(pr.sum() - 1) < 1e-12 and np.all(pr >= 0)
                                       and 0 <= Jn <= 1 and abs((pr[0] + pr[1]) * Jn - J) < 1e-12))
    return dict(gate=gate, energy_residual=A["diag"]["max_energy_residual"], crn_identical=A["traj_hash"] == A2["traj_hash"],
                null_A_eq_B=bool(np.array_equal(A0["traj"], B0["traj"])), gap_err_max_kcal=A["diag"]["gap_err_max_kcal"],
                kernel=kern, kernel_all_ok=all(v["ok"] for v in kern.values()),
                bounds_ok=bool(0 <= beh.psi_A <= 1 and all(0 <= v <= 1 for v in beh.J_eff_domain.values())),
                status=gate["status"], withheld=gate["withheld"])


# ------------------------------------------------------------------ TRACE (changed paths)
def _fixed_items(kind):
    def g(I, store, now, week, ps):
        it = []
        if kind in ("energy", "both"):
            it.append(dict(item_id=f"w{week}-energy", domain="energy", target_var="energy_rel", direction="decrease", magnitude=0.10,
                           unit="relative", valid_days=7, constraints={}, appropriate=True, source="trace"))
        if kind in ("protein", "both"):
            it.append(dict(item_id=f"w{week}-protein", domain="protein", target_var="protein_g_per_kg", direction="increase", magnitude=1.6,
                           unit="g/kg", valid_days=7, constraints={}, appropriate=True, source="trace"))
        return it
    return g


def _meal_sums(res, days):
    rows = [r for r in res["event_rows"] if r["table"] == "Meal"]
    k = dict(kcal=sum(r["energy_kcal"] for r in rows) / days, P=sum(r["protein_g"] for r in rows) / days,
             C=sum(r["carbs_g"] for r in rows) / days, F=sum(r["fat_g"] for r in rows) / days)
    k["macro_kcal"] = 4 * k["C"] + 4 * k["P"] + 9 * k["F"]
    return k


def trace() -> dict:
    days = 56
    out = {}
    for kind, pe in (("energy", "additive"), ("protein", "additive"), ("protein", "isocaloric")):
        sym, beh = fe.r3_reference(decomposition="all_accept", protein_energy=pe)
        i, P = first_ok(sym, beh)
        A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, guidance_fn=_fixed_items(kind), keep_events=True)
        B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, guidance_fn=_fixed_items(kind), keep_events=True)
        ma, mb = _meal_sums(A, days), _meal_sums(B, days)
        uEI = np.mean([u["EI"] for u in B["u_log"]]) - np.mean([u["EI"] for u in A["u_log"]])
        fP = np.mean([u["fP"] for u in B["u_log"]]) - np.mean([u["fP"] for u in A["u_log"]])
        out[f"{kind}:{pe}"] = dict(
            decisions=dict(collections.Counter(d["D"] for d in B["decisions"])),
            record_B_minus_A={k: mb[k] - ma[k] for k in ma}, physiology_EI_kJ_B_minus_A=float(uEI), fP_B_minus_A=float(fP),
            outcome_B_minus_A={k: B["outcomes"][k] - A["outcomes"][k] for k in ("W", "FM", "SMM")},
            gap_ratio_A=(ma["kcal"] - ma["macro_kcal"]) / ma["macro_kcal"], gap_ratio_B=(mb["kcal"] - mb["macro_kcal"]) / mb["macro_kcal"],
            gap_err_max_kcal=B["diag"]["gap_err_max_kcal"], energy_residual=B["diag"]["max_energy_residual"],
            evaluations=dict(collections.Counter(e.get("category", e["status"]) for e in B["item_evaluations"])))
    # pi_A rule: A world with psi = 0 vs psi_hat, same person (executed sessions from records)
    sym, beh = fe.r3_reference()
    i, P = first_ok(sym, beh)
    s0, b0 = fe.r3_reference(psi_A=0.0)
    r1 = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True)
    r0 = fe.simulate_world(P, i, "A", s0, b0, SEED, days=days, keep_events=True)
    n = lambda r: sum(1 for e in r["event_rows"] if e["table"] == "WorkoutSession") / (days / 7)
    out["pi_A_rule_any"] = dict(sessions_per_week_psi_hat=n(r1), sessions_per_week_psi0=n(r0),
                                SMM_diff=r1["outcomes"]["SMM"] - r0["outcomes"]["SMM"], S_bench_diff=r1["outcomes"]["S_bench"] - r0["outcomes"]["S_bench"])
    # per-session inclusion: exercises per session from records
    ex_per = collections.defaultdict(set)
    for e in r1["event_rows"]:
        if e["table"] == "WorkoutSet":
            ex_per[e["performed_at"][:10]].add(e["exercise"])
    out["session_inclusion"] = dict(q=P["bp"].session_inclusion, repertoire=len(P["traits"].lifts_done) + len(P["traits"].accessories),
                                    mean_exercises_per_session=float(np.mean([len(v) for v in ex_per.values()])) if ex_per else None,
                                    min_exercises_per_session=min((len(v) for v in ex_per.values()), default=None))
    return out


# ------------------------------------------------------------------ SAMPLE (behaviour, world A)
def sample(ref: str, n: int = 200, days: int = 56) -> dict:
    sym, beh = (fe.r3_reference() if ref == "R3" else fe.r2_reference())
    res = dict(persons=0, setup_failures=0, lifts={l: collections.Counter() for l in fp.LIFTS})
    sess, sets_wk, ex_sess, none3 = [], [], [], 0
    for i in range(n):
        P, info = setup(i, sym, beh, n=n)
        if P is None:
            res["setup_failures"] += 1
            continue
        r = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True)
        res["persons"] += 1
        sess.append(sum(1 for e in r["event_rows"] if e["table"] == "WorkoutSession") / (days / 7))
        ws = [e for e in r["event_rows"] if e["table"] == "WorkoutSet"]
        sets_wk.append(len(ws) / (days / 7))
        by = collections.defaultdict(set)
        for e in ws:
            by[e["performed_at"][:10]].add(e["exercise"])
        ex_sess.extend(len(v) for v in by.values())
        st = {l: r["primary_e1rm"][l]["status"] for l in fp.LIFTS}
        for l in fp.LIFTS:
            res["lifts"][l][st[l]] += 1
        none3 += all(l not in P["traits"].lifts_done for l in fp.LIFTS)
    N = res["persons"]
    res["lifts"] = {l: dict(c, repertoire_share=None) for l, c in res["lifts"].items()}
    for l in fp.LIFTS:
        c = res["lifts"][l]
        c["ok_share"] = c.get("ok", 0) / N
        c["not_performed_share"] = c.get("not_performed", 0) / N
        c["not_evaluable_share"] = c.get("not_evaluable", 0) / N
    res.update(sessions_per_week=dict(mean=float(np.mean(sess)), q=np.quantile(sess, [0.25, 0.5, 0.75]).tolist()),
               sets_per_week=dict(mean=float(np.mean(sets_wk)), q=np.quantile(sets_wk, [0.25, 0.5, 0.75]).tolist()),
               exercises_per_session=dict(mean=float(np.mean(ex_sess)) if ex_sess else None), no_big_three_share=none3 / N,
               days=days, evaluation_window="last 28 days (existing rule)")
    return res


# ------------------------------------------------------------------ PILOT
def behaviour_summary(r, days):
    ev = r["event_rows"]
    wk = days / 7
    sets = [e for e in ev if e["table"] == "WorkoutSet" and e["set_type"] == "working"]
    direct = [e for e in sets if bv.ALL_EXERCISES[e["exercise"]]["role"] == "direct" and e["weight_kg"]]
    meals = [e for e in ev if e["table"] == "Meal"]
    sl = [e for e in ev if e["table"] == "SleepRecord"]
    cf = [e for e in ev if e["table"] == "CaffeineIntake"]
    last_caf = collections.defaultdict(float)
    for e in cf:
        h = int(e["consumed_at"][11:13]) + int(e["consumed_at"][14:16]) / 60
        last_caf[e["consumed_at"][:10]] = max(last_caf[e["consumed_at"][:10]], h)
    out = dict(sessions_wk=sum(1 for e in ev if e["table"] == "WorkoutSession") / wk, sets_wk=len(sets) / wk,
               reps_mean=float(np.mean([e["reps"] for e in sets])) if sets else None,
               load_direct_mean=float(np.mean([e["weight_kg"] for e in direct])) if direct else None,
               kcal_d=sum(e["energy_kcal"] for e in meals) / days, C_g_d=sum(e["carbs_g"] for e in meals) / days,
               P_g_d=sum(e["protein_g"] for e in meals) / days, F_g_d=sum(e["fat_g"] for e in meals) / days,
               sleep_h=float(np.mean([e["total_sleep_min"] for e in sl])) / 60 if sl else None,
               caffeine_mg_d=sum(e["caffeine_mg"] or 0 for e in cf) / days,
               caffeine_last_h=float(np.mean(list(last_caf.values()))) if last_caf else None)
    for l in fp.LIFTS:
        ex = fe._direct_ex(l)
        out[f"sets_wk_{l}"] = sum(1 for e in sets if e["exercise"] == ex) / wk
    return out


def _pair(i, sym, beh, days):
    P, info = setup(i, sym, beh)
    if P is None:
        return None, info
    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True)
    B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, keep_events=True)
    ba, bb = behaviour_summary(A, days), behaviour_summary(B, days)
    x0 = fp.outcomes(P["model"], P["x0"])
    e1 = {}
    for l in fp.LIFTS:
        a, b = A["primary_e1rm"][l], B["primary_e1rm"][l]
        e1[l] = dict(A=a["value"], B=b["value"], status_A=a["status"], status_B=b["status"],
                     diff=(b["value"] - a["value"]) if (a["value"] is not None and b["value"] is not None) else None)
    return dict(idx=i, pid=P["pid"], sex=info["sex"], age=info["age"], lifts=list(P["traits"].lifts_done),
                status=(A["status"], B["status"]), days=(A["days_completed"], B["days_completed"]),
                behaviour_A=ba, behaviour_B_minus_A={k: (bb[k] - ba[k]) if (ba[k] is not None and bb[k] is not None) else None for k in ba},
                A_change={k: A["outcomes"][k] - x0[k] for k in OUTS}, B_change={k: B["outcomes"][k] - x0[k] for k in OUTS},
                diff_latent={k: B["outcomes"][k] - A["outcomes"][k] for k in OUTS}, e1rm=e1,
                D_counts=dict(collections.Counter(x["D"] for x in B["decisions"])),
                adherence=dict(collections.Counter(x.get("category", x["status"]) for x in B["item_evaluations"])),
                failures=[A["diag"]["failure"], B["diag"]["failure"]]), info


def _stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return dict(n=0)
    a = np.array(v, float)
    return dict(n=len(a), mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None, min=float(a.min()),
                q25=float(np.quantile(a, 0.25)), median=float(np.median(a)), q75=float(np.quantile(a, 0.75)), max=float(a.max()))


def scenario(sym, beh, days=fe.DAYS, n_pairs=c2.N_PAIRS, keep_pairs=False):
    pairs, fails, i = [], [], 0
    while len(pairs) < n_pairs and i < 40:
        r, info = _pair(i, sym, beh, days)
        if r is None:
            fails.append(dict(idx=i, failure=info.get("failure")))
        else:
            pairs.append(r)
        i += 1
    out = dict(n_pairs=len(pairs), setup_failures=fails, run_failures=[p["idx"] for p in pairs if any(p["failures"])],
               behaviour_B_minus_A={k: _stats([p["behaviour_B_minus_A"][k] for p in pairs]) for k in pairs[0]["behaviour_B_minus_A"]},
               behaviour_A={k: _stats([p["behaviour_A"][k] for p in pairs]) for k in pairs[0]["behaviour_A"]},
               B_minus_A={k: _stats([p["diff_latent"][k] for p in pairs]) for k in OUTS},
               A_change={k: _stats([p["A_change"][k] for p in pairs]) for k in OUTS},
               B_change={k: _stats([p["B_change"][k] for p in pairs]) for k in OUTS})
    for l in fp.LIFTS:
        out[f"e1RM_{l}"] = dict(diff=_stats([p["e1rm"][l]["diff"] for p in pairs]),
                                A_value=_stats([p["e1rm"][l]["A"] for p in pairs]), B_value=_stats([p["e1rm"][l]["B"] for p in pairs]),
                                status_counts=dict(collections.Counter(f"{p['e1rm'][l]['status_A']}/{p['e1rm'][l]['status_B']}" for p in pairs)))
    if keep_pairs:
        out["pairs"] = pairs
    return out


def attribution_set() -> dict:
    """Each R3 change applied alone on top of the R2 reference (prereg section 3)."""
    r3 = json.load(open(fe.R3_EST))
    sel = r3["selection"]
    sym2, beh2 = fe.r2_reference()
    jd2 = dict(beh2.J_eff_domain)
    J_s = r3["J_sessions"]["J"]
    return {
        "energy response (J_E)": dict(J_eff_domain=dict(jd2, energy=r3["J_energy"]["J"])),
        "protein response (J_P, additive)": dict(J_eff_domain=dict(jd2, protein=r3["J_protein"]["J"]), protein_energy="additive"),
        "psi_A rule + value": dict(psi_A=r3["psi_A"]["R3_rule"]["psi"], pi_A_rule="any"),
        "sessions/sets/load J (Gavanda re-read)": dict(J_eff_domain=dict(jd2, sessions=J_s, sets=J_s, load=J_s)),
        "alpha_P (full ODE)": dict(alpha_P=r3["alpha_P"]["reference"]["alpha"]),
        "exercise selection": dict(p_do_lift=tuple(sel["p_do_lift"]), accessory_share=sel["accessory_share"], session_inclusion=sel["session_inclusion"]),
    }


def uncertainty_set() -> dict:
    r3 = json.load(open(fe.R3_EST))
    est2 = json.load(open(fe.R2_EST))
    a = r3["alpha_P"]
    jm = a["joint_c_M_kappa"]
    out = {
        "J_E per-period lo (months 6-24)": dict(J_eff_domain=dict(energy=r3["J_energy"]["structural_range"][0])),
        "J_E per-period hi (months 0-6)": dict(J_eff_domain=dict(energy=r3["J_energy"]["structural_range"][1])),
        "J_P lo": dict(J_eff_domain=dict(protein=r3["J_protein"]["ci"][0])),
        "protein isocaloric (R2 rule)": dict(protein_energy="isocaloric"),
        "J_sessions lo": dict(J_eff_domain=dict(sessions=r3["J_sessions"]["range"][0], sets=r3["J_sessions"]["range"][0], load=r3["J_sessions"]["range"][0])),
        "J_sessions hi": dict(J_eff_domain=dict(sessions=r3["J_sessions"]["range"][1], sets=r3["J_sessions"]["range"][1], load=r3["J_sessions"]["range"][1])),
        "sets/load withheld": dict(J_eff_domain=dict(sets=None, load=None)),
        "sleep J lo (Tasali TST)": dict(J_eff_domain=dict(sleep=r3["J_sleep"]["range"][0])),
        "caffeine withheld": dict(J_eff_domain=dict(caffeine=None)),
        "psi_A lo": dict(psi_A=r3["psi_A"]["R3_rule_bounds"]["lo"]), "psi_A hi": dict(psi_A=min(1.0, r3["psi_A"]["R3_rule_bounds"]["hi"] or 1.0)),
        "psi_A R2 rule": dict(psi_A=0.58, pi_A_rule="deficit"),
        "D later = reject": dict(decomposition="oba_later_reject"), "D all_or_none": dict(decomposition="all_or_none"),
        "alpha_P = 0 (supplement energy explains Morton)": dict(alpha_P=0.0),
        "alpha_P dFFM CI lo": dict(alpha_P=a["ci_dFFM"][0]), "alpha_P dFFM CI hi": dict(alpha_P=a["ci_dFFM"][1]),
        "c_M lo (kappa, alpha refit)": dict(smm_shape_par=jm["lo"]["c_M"], k_M=jm["lo"]["kappa"], alpha_P=jm["lo"]["alpha"]),
        "c_M hi (kappa, alpha refit)": dict(smm_shape_par=jm["hi"]["c_M"], k_M=jm["hi"]["kappa"], alpha_P=jm["hi"]["alpha"]),
        "selection R2 (q = 1)": dict(p_do_lift=tuple(est2["pi0"]["exercise_selection"]["p_do_lift"]),
                                    accessory_share=est2["pi0"]["exercise_selection"]["accessory_share"], session_inclusion=1.0),
    }
    return out


def pilot() -> dict:
    t0 = time.time()
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS)
    s2, b2 = fe.r2_reference()
    s3, b3 = fe.r3_reference()
    out["gate_R3"] = fe.run_gate(s3, b3)
    out["R2_reference"] = scenario(s2, b2)
    out["R3_reference"] = scenario(s3, b3, keep_pairs=True)
    out["attribution_on_R2"] = {}
    for name, over in attribution_set().items():
        s, b = fe.r2_reference()
        for k, v in over.items():
            if k in ("p_do_lift", "accessory_share", "session_inclusion"):
                b.pi0 = dict(b.pi0, **{k: v})
            elif k == "J_eff_domain":
                b.J_eff_domain = v
                for d, j in v.items():
                    b.status[f"J_eff:{d}"] = "scenario" if j is not None else "none"
            elif hasattr(s, k) and k != "status":
                setattr(s, k, v)
            else:
                setattr(b, k, v)
        r = scenario(s, b)
        out["attribution_on_R2"][name] = dict(override={k: str(v) for k, v in over.items()}, **{k: r[k] for k in r if k != "pairs"})
    out["uncertainty_R3"] = {}
    for name, over in uncertainty_set().items():
        s, b = fe.r3_reference(**over)
        r = scenario(s, b)
        out["uncertainty_R3"][name] = dict(override={k: str(v) for k, v in over.items()}, **{k: r[k] for k in r if k != "pairs"})
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer, np.bool_)) else str(o))
    return out


def main():
    t0 = time.time()
    res = dict(R3_regression=regression(), trace=trace(), sample=dict(R3=sample("R3"), R2=sample("R2")))
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer, np.bool_)) else str(o))
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        p = pilot()
        print(json.dumps(dict(R3=p["R3_reference"]["B_minus_A"], R2=p["R2_reference"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    else:
        r = main()
        print(json.dumps({k: v for k, v in r.items() if k != "sample"}, indent=1, default=str)[:8000])
        print(json.dumps({k: {kk: v[kk] for kk in ("persons", "lifts", "sessions_per_week", "sets_per_week", "exercises_per_session", "no_big_three_share")}
                          for k, v in r["sample"].items()}, indent=1, default=str))
