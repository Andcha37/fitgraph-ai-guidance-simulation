"""FG-RESET-001-R4 checks, trace, replay, behaviour sample and offline pilot (docs/fg_reset_001_r4_prereg.md).

  REG      gate, R3 reproduction with the error switched back on, null A = B, CRN, energy residual, kernels
  TRACE    sleep / caffeine -> q -> A -> reps / RIR -> next load -> g, g_M -> S, M -> recorded e1RM (stage by stage)
  REPLAY   stored real FitGraph Guidance outputs (FG-P5-001b live, 4 weeks) -> parser -> kernel -> records -> ODE input
  SAMPLE   behaviour sample (world A): Analytics response in executed sessions, e1RM denominators
  PILOT    10 pairs x 364 d (same persons / seed / CRN as R3): R3 vs R4, one change at a time on R3, changed-quantity uncertainty;
           outcome statistics only over pairs whose two worlds completed 364 days (failures reported separately)
Unrestricted synthetic population only. Outputs: calibration/fg_r4_checks.json, calibration/fg_r4_pilot.json.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_r3_checks as c3  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import guidance_parser as gp  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r4_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_r4_pilot.json")
LIVE = os.path.join(ROOT, "results", "p5_001b_live", "live", "report.json")
SEED = fc.SEED
OUTS = c2.OUTS
J = lambda o: float(o) if isinstance(o, (np.floating, np.integer, np.bool_)) else str(o)


def r3_original(**over):
    """R3 reference with the R3 error (item energy condition ignored): reproduces the committed R3 pilot."""
    return fe.r3_reference(honour_item_energy=False, **over)


def three_lift_person(sym, beh, n=40):
    for i in range(n):
        P, info = c3.setup(i, sym, beh)
        if P is not None and len(P["traits"].lifts_done) == 3:
            return i, P
    raise RuntimeError("no person with the three lifts")


# ------------------------------------------------------------------ REG
def regression() -> dict:
    sym, beh = fe.r4_reference()
    gate = fe.run_gate(sym, beh)
    i, P = c3.first_ok(sym, beh)
    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=84)
    A2 = fe.simulate_world(P, i, "A", sym, beh, SEED, days=84)
    s0, b0 = fe.r4_reference(J_eff_domain={d: 0.0 for d in beh.J_eff_domain})
    B0 = fe.simulate_world(P, i, "B", s0, b0, SEED, days=84)
    A0 = fe.simulate_world(P, i, "A", s0, b0, SEED, days=84)
    kern = {}
    for d in beh.J_eff_domain:
        p, Jn = beh.kernel(d)
        kern[d] = dict(probs=p.tolist(), J=Jn, EJ=float((p[0] + p[1]) * Jn), sum=float(p.sum()))
    return dict(gate=dict(results_reportable=gate["results_reportable"], model_label=gate["model_label"], withheld=gate["withheld"],
                          status=gate["status"]),
                crn_identical=A["traj_hash"] == A2["traj_hash"], null_A_equals_B=B0["traj_hash"] == A0["traj_hash"],
                max_energy_residual=max(A["diag"]["max_energy_residual"], B0["diag"]["max_energy_residual"]),
                smm_le_ffm=A["diag"]["smm_le_ffm"], leak_max_seconds=A["leak_max_seconds"], kernels=kern,
                kernels_ok=all(abs(k["sum"] - 1) < 1e-12 and abs(k["EJ"] - beh.J_eff_domain[d]) < 1e-12 for d, k in kern.items()))


# ------------------------------------------------------------------ TRACE (R4-5)
def _item(tv, direction, mag, unit, **c):
    return dict(domain=tv.split("_")[0], target_var=tv, direction=direction, magnitude=mag, unit=unit, valid_days=7, constraints=c,
                appropriate=True, source="trace")


def trace_sleep_caffeine(days: int = 182) -> dict:
    items = {"sleep +30 min (bedtime)": [dict(_item("bedtime", "increase", 30, "min earlier"), domain="sleep")],
             "caffeine before 12:00": [dict(_item("caffeine_latest_h", "decrease", 12.0, "clock hour"), domain="caffeine")],
             "caffeine -50 %": [dict(_item("caffeine_rel", "decrease", 0.5, "relative"), domain="caffeine")]}
    sym, beh = fe.r4_reference(decomposition="all_accept", J_eff_domain=dict(sleep=1.0, caffeine=1.0))
    i, P = three_lift_person(sym, beh)
    out = dict(person=i, lifts=list(P["traits"].lifts_done), caffeine_mg=P["traits"].caffeine_mg, days=days)
    for name, its in items.items():
        g = lambda I, store, now, week, ps, its=its: [dict(it, item_id=f"w{week}-{k}") for k, it in enumerate(its)]
        A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, guidance_fn=g, keep_events=True)
        B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, guidance_fn=g, keep_events=True)
        ua, ub = A["u_log"], B["u_log"]
        both = [d for d in range(len(ua)) if ua[d]["q"] is not None and ub[d]["q"] is not None]
        dq = [float(np.max(np.abs(np.array(ub[d]["q"]) - np.array(ua[d]["q"])))) for d in both]
        dA = [np.array(ub[d]["A"]) - np.array(ua[d]["A"]) for d in both]
        key = lambda e: (e["performed_at"], e["exercise"], e["set_index"])
        sa = {key(e): e for e in A["event_rows"] if e["table"] == "WorkoutSet" and bv.ALL_EXERCISES[e["exercise"]]["role"] == "direct"}
        sb = {key(e): e for e in B["event_rows"] if e["table"] == "WorkoutSet" and bv.ALL_EXERCISES[e["exercise"]]["role"] == "direct"}
        common = sorted(set(sa) & set(sb))
        n = len(common)
        reps_diff = sum(sa[k]["reps"] != sb[k]["reps"] for k in common)
        rir_diff = sum(sa[k]["rir"] != sb[k]["rir"] for k in common)
        w_diff = sum(sa[k]["weight_kg"] != sb[k]["weight_kg"] for k in common)
        plan_cap = sum(sa[k]["reps"] == sb[k]["reps"] and sa[k]["rir"] != sb[k]["rir"] for k in common)
        g_diff = max((float(np.max(np.abs(np.array(ub[d]["g"]) - np.array(ua[d]["g"])))) for d in range(min(len(ua), len(ub)))), default=0.0)
        gM_diff = max((abs(ub[d]["gM"] - ua[d]["gM"]) for d in range(min(len(ua), len(ub)))), default=0.0)
        rec = lambda r: [e for e in r["event_rows"] if e["table"] == "SleepRecord"]
        cafr = lambda r: [e for e in r["event_rows"] if e["table"] == "CaffeineIntake"]
        out[name] = dict(
            records=dict(sleep_h_B_minus_A=float(np.mean([e["total_sleep_min"] for e in rec(B)]) - np.mean([e["total_sleep_min"] for e in rec(A)])) / 60,
                         caffeine_mg_B_minus_A=(sum(e["caffeine_mg"] for e in cafr(B)) - sum(e["caffeine_mg"] for e in cafr(A))) / days),
            sessions_both=len(both), q_mean_abs_diff=float(np.mean(dq)) if dq else None, q_nonzero=int(sum(x > 1e-12 for x in dq)),
            A_rel_mean_diff=[float(np.mean([a[j] for a in dA]) / np.mean([ua[d]["A"][j] for d in both])) if both else None for j in range(3)],
            direct_sets_common=n, reps_changed=reps_diff, rir_changed=rir_diff, load_changed=w_diff, rir_only_changed_reps_capped=plan_cap,
            g_max_abs_diff=g_diff, gM_max_abs_diff=gM_diff,
            latent_end_B_minus_A={k: B["outcomes"][k] - A["outcomes"][k] for k in ("S_bench", "S_squat", "S_deadlift", "SMM")},
            record_e1rm={l: dict(A=A["primary_e1rm"][l]["value"], B=B["primary_e1rm"][l]["value"], status=(A["primary_e1rm"][l]["status"], B["primary_e1rm"][l]["status"]))
                         for l in fp.LIFTS},
            stage=None)
        o = out[name]
        o["stage"] = ("q unchanged" if o["q_nonzero"] == 0 else "A changes; " + ("reps change" if reps_diff else "reps capped at the plan")
                      + ("; RIR changes" if rir_diff else "; RIR unchanged") + ("; next load changes" if w_diff else "; load unchanged")
                      + ("; dose g changes" if g_diff > 0 else "; dose unchanged"))
    return out


# ------------------------------------------------------------------ REPLAY (R4-4)
def replay(weeks: int = 8) -> dict:
    rep = json.load(open(LIVE, encoding="utf-8"))
    stored = {g["week"]: g["items"] for g in rep["guidance"]}
    sym, beh = fe.r4_reference()
    i, P = three_lift_person(sym, beh)
    logs = []

    def g(I, store, now, week, ps):
        if week not in stored:
            return []
        ref = gp.observed_reference(store, now)
        items, log = gp.parse_items(stored[week], ps, ref, week)
        logs.append(dict(week=week, n_source=len(stored[week]), parse_log=log, targets=[dict(target_var=t["target_var"], domain=t["domain"],
                         value=t["value"], reference=t["reference"], unit=t["unit"], constraints={k: v for k, v in t["constraints"].items() if k != "spec"})
                         for t in items], reference={k: v for k, v in ref.items() if k != "last_set"}))
        return items

    A = fe.simulate_world(P, i, "A", sym, beh, SEED, days=weeks * 7, keep_events=True)
    B = fe.simulate_world(P, i, "B", sym, beh, SEED, days=weeks * 7, guidance_fn=g, keep_events=True)
    reasons = collections.Counter(l["reason"] for w in logs for l in w["parse_log"])
    dec = collections.Counter(f"{d['target_var'].split(':')[0]}:{d['D']}" for d in B["decisions"])
    ev = [dict(week=e["week"], target_var=e["target_var"], D=e["D"], J=e["J"], status=e["status"], category=e.get("category"),
               y_pre=e.get("y_pre"), target=e.get("target"), y=e.get("y"), reason=e.get("reason")) for e in B["item_evaluations"]]
    ba, bb = c3.behaviour_summary(A, weeks * 7), c3.behaviour_summary(B, weeks * 7)
    return dict(source="stored real FitGraph Guidance outputs (FG-P5-001b live, 2026-12-07); replay, no new call; not a real LLM run",
                person=i, lifts=list(P["traits"].lifts_done), weeks_with_guidance=sorted(stored), parse=logs, parse_reasons=dict(reasons),
                decisions=dict(dec), evaluations=ev, withheld_domains=sorted({d["target_var"].split(":")[0] for d in B["decisions"] if d["D"] == "withheld"}),
                behaviour_B_minus_A={k: (bb[k] - ba[k]) if (ba[k] is not None and bb[k] is not None) else None for k in ba},
                physiology_input=dict(EI_equal=all(abs(a["EI"] - b["EI"]) < 1e-9 for a, b in zip(A["u_log"], B["u_log"])),
                                      g_max_abs_diff=max(float(np.max(np.abs(np.array(a["g"]) - np.array(b["g"])))) for a, b in zip(A["u_log"], B["u_log"]))),
                outcome_B_minus_A={k: B["outcomes"][k] - A["outcomes"][k] for k in OUTS},
                status=(A["status"], B["status"]), days=(A["days_completed"], B["days_completed"]))


# ------------------------------------------------------------------ SAMPLE
def sample(n: int = 200, days: int = 56) -> dict:
    sym, beh = fe.r4_reference()
    s0, b0 = fe.r4_reference(psi_A=0.0)
    res = dict(planned=n, persons=0, setup_failures=[], lifts={l: collections.Counter() for l in fp.LIFTS})
    sess, sess0, none3 = [], [], 0
    for i in range(n):
        P, info = c3.setup(i, sym, beh, n=n)
        if P is None:
            res["setup_failures"].append(dict(idx=i, failure=info.get("failure")))
            continue
        r = fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True)
        r0 = fe.simulate_world(P, i, "A", s0, b0, SEED, days=days, keep_events=True)
        res["persons"] += 1
        cnt = lambda x: sum(1 for e in x["event_rows"] if e["table"] == "WorkoutSession" and e["started_at"] >= (bv.T0 + timedelta(days=7)).isoformat()) / (days / 7 - 1)
        sess.append(cnt(r))
        sess0.append(cnt(r0))
        for l in fp.LIFTS:
            res["lifts"][l][r["primary_e1rm"][l]["status"]] += 1
        none3 += all(l not in P["traits"].lifts_done for l in fp.LIFTS)
    N = res["persons"]
    res["lifts"] = {l: dict(c, ok_share=c.get("ok", 0) / N, not_performed_share=c.get("not_performed", 0) / N,
                            not_evaluable_share=c.get("not_evaluable", 0) / N) for l, c in res["lifts"].items()}
    res.update(no_big_three_share=none3 / N, days=days,
               analytics_response=dict(sessions_wk_R4=float(np.mean(sess)), sessions_wk_no_analytics=float(np.mean(sess0)),
                                       dN=float(np.mean(sess) - np.mean(sess0)), weeks="1..7 (week 0 has no Analytics)"))
    return res


# ------------------------------------------------------------------ PILOT
def scenario(sym, beh, days=fe.DAYS, n_pairs=c2.N_PAIRS, keep_pairs=False):
    """Pairs of the first n_pairs persons with a successful set-up (same persons as R3). Outcome statistics use only pairs whose
    two worlds completed `days` days; set-up failures, run failures and days completed are reported separately."""
    pairs, setup_fail, i = [], [], 0
    while len(pairs) < n_pairs and i < 40:
        r, info = c3._pair(i, sym, beh, days)
        if r is None:
            setup_fail.append(dict(idx=i, failure=info.get("failure")))
        else:
            pairs.append(r)
        i += 1
    done = [p for p in pairs if p["status"] == ("completed", "completed") and p["days"] == (days, days)]
    acc = dict(planned_pairs=n_pairs, persons_tried=i, setup_failures=setup_fail, initialised=len(pairs),
               A_completed=sum(p["status"][0] == "completed" for p in pairs), B_completed=sum(p["status"][1] == "completed" for p in pairs),
               pairs_completed=len(done), incomplete=[dict(idx=p["idx"], status=p["status"], days=p["days"], failures=p["failures"]) for p in pairs if p not in done])
    out = dict(accounting=acc, n_pairs=len(done),
               behaviour_B_minus_A={k: c3._stats([p["behaviour_B_minus_A"][k] for p in done]) for k in done[0]["behaviour_B_minus_A"]},
               behaviour_A={k: c3._stats([p["behaviour_A"][k] for p in done]) for k in done[0]["behaviour_A"]},
               B_minus_A={k: c3._stats([p["diff_latent"][k] for p in done]) for k in OUTS},
               A_change={k: c3._stats([p["A_change"][k] for p in done]) for k in OUTS},
               B_change={k: c3._stats([p["B_change"][k] for p in done]) for k in OUTS},
               adherence=dict(sum((collections.Counter(p["adherence"]) for p in done), collections.Counter())),
               D_counts=dict(sum((collections.Counter(p["D_counts"]) for p in done), collections.Counter())))
    for l in fp.LIFTS:
        out[f"e1RM_{l}"] = dict(diff=c3._stats([p["e1rm"][l]["diff"] for p in done]),
                                A_value=c3._stats([p["e1rm"][l]["A"] for p in done]), B_value=c3._stats([p["e1rm"][l]["B"] for p in done]),
                                status_counts=dict(collections.Counter(f"{p['e1rm'][l]['status_A']}/{p['e1rm'][l]['status_B']}" for p in done)),
                                in_repertoire=sum(l in p["lifts"] for p in done))
    if keep_pairs:
        out["pairs"] = done
    return out


def pilot_sets() -> tuple[dict, dict]:
    r4 = json.load(open(fe.R4_EST))
    psi, jp = r4["psi_A"]["fit"]["psi_reference"], r4["J_protein"]
    single = {   # each R4 change alone on the R3 reference as committed (error on)
        "energy condition honoured (code fix)": dict(honour_item_energy=True),
        "Analytics rule 'discrepancy' + psi_A": dict(pi_A_rule="discrepancy", psi_A=psi),
        "sleep Analytics withheld": dict(psi_A_sleep=0.0),
        "J_P PROMISS (all_or_none)": dict(J_eff_domain=dict(protein=jp["J_P"]), decomposition_domain={"protein": "all_or_none"}),
    }
    unc = {      # changed quantities only, on the R4 reference
        "psi_A R3 rule ('any', 0.732)": dict(pi_A_rule="any", psi_A=json.load(open(fe.R3_EST))["psi_A"]["R3_rule"]["psi"]),
        "sleep Analytics R3 transfer (0.732)": dict(psi_A_sleep=json.load(open(fe.R3_EST))["psi_A"]["R3_rule"]["psi"]),
        "J_P all_accept (0.295)": dict(J_eff_domain=dict(protein=jp["decompositions"]["all_accept"]["J_eff"]), decomposition_domain={"protein": "all_accept"}),
        "J_P = 1 (R3 boundary)": dict(J_eff_domain=dict(protein=1.0), decomposition_domain={}),
    }
    return single, unc


def pilot() -> dict:
    t0 = time.time()
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS)
    s3, b3 = r3_original()
    s4, b4 = fe.r4_reference()
    out["gate_R4"] = fe.run_gate(s4, b4)
    out["R3_reference_rerun"] = scenario(s3, b3)
    out["R4_reference"] = scenario(s4, b4, keep_pairs=True)
    single, unc = pilot_sets()
    out["single_change_on_R3"] = {}
    for name, over in single.items():
        s, b = r3_original(**{k: v for k, v in over.items() if k != "honour_item_energy"})
        if "honour_item_energy" in over:
            b.honour_item_energy = over["honour_item_energy"]
        r = scenario(s, b)
        out["single_change_on_R3"][name] = dict(override={k: str(v) for k, v in over.items()}, **r)
    out["uncertainty_R4"] = {}
    for name, over in unc.items():
        s, b = fe.r4_reference(**over)
        out["uncertainty_R4"][name] = dict(override={k: str(v) for k, v in over.items()}, **scenario(s, b))
    out["default_protein_policy"] = "not run: every mock protein item states energy_neutral, so the default for items without a condition is never used by the mock"
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=J)
    return out


def main():
    t0 = time.time()
    res = dict(R4_regression=regression(), trace_sleep_caffeine=trace_sleep_caffeine(), replay=replay(), sample=sample())
    for k, f in (("db_shacl", "shacl.json"), ("db_reconcile", "reconcile.json")):     # fg_reset_shacl.py export_r4 / validate / reconcile
        fp_ = os.path.join(ROOT, "results", "fg_reset", f)
        if os.path.exists(fp_):
            r = json.load(open(fp_, encoding="utf-8"))
            res[k] = {kk: v for kk, v in r.items() if kk != "db"}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT, "w"), indent=1, default=J)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        p = pilot()
        print(json.dumps(dict(R4=p["R4_reference"]["B_minus_A"], R3=p["R3_reference_rerun"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    elif len(sys.argv) > 1:
        print(json.dumps(globals()[sys.argv[1]](), indent=1, default=J)[:20000])
    else:
        r = main()
        print(json.dumps({k: v for k, v in r.items() if k not in ("sample", "replay")}, indent=1, default=J)[:12000])
