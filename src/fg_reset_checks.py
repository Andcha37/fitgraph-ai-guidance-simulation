"""FG-RESET-001(-R1) pre-registered code / mathematical checks (docs/fg_reset_001_prereg.md section 3,
docs/fg_reset_001_r1_prereg.md section 3).

Every check here runs on a TECHNICAL FIXTURE: the unidentified symbols are given labelled engineering values so that the
code can execute. The checks verify the code (identities, reductions, time order, CRN, numerics, connectivity); they say
nothing about the size of any effect, and no output of this file is a research result.
Population: synthetic demo generator (`pilot_engine.demo_population`) with the synthetic nutrition fixture
(`nutrition_joint.demo_params`): no restricted data.
Output: calibration/fg_reset_checks.json.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import nutrition_joint as nj  # noqa: E402
import physiology_hall as ph  # noqa: E402
import pilot_engine as pe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "fg_reset_checks.json")
SEED = 20261207
FIXTURE = "technical_fixture_FG-RESET-001-R1 (engineering values for code checks; not estimates)"
OUTCOMES = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift")


def fixtures(**over) -> tuple[fp.Symbols, fe.BehaviourR]:
    sym = fp.Symbols(V_ref=6.0, V_B=10.0, smm_shape="loglin", smm_shape_par=6.0, k_M=0.034, RIR_B=2.0, P_B=1.4, alpha_P=0.5,
                     fixture_label=FIXTURE)
    beh = fe.BehaviourR(psi_A=0.3, p_accept=0.4, p_modify=0.2, J_accept=0.7, J_modify=0.35, pi0_L3_accepted=True, fixture_label=FIXTURE)
    for k, v in over.items():
        setattr(sym if hasattr(sym, k) else beh, k, v)
    return sym, beh


_POP = {}


def population(n: int = 3):
    if n not in _POP:
        _POP[n] = (pe.demo_population(n, SEED), json.load(open(fe.OPL))["fits"], nj.demo_params())
    return _POP[n]


def person(i: int = 0, sym=None, row_over: dict | None = None, row_fn=None):
    pop, opl, nut = population(max(3, i + 1))
    sym = sym or fixtures()[0]
    row = dict(pop.iloc[i].to_dict(), **(row_over or {}))
    if row_fn is not None:
        row = row_fn(row)
    P, info = fe.setup_person(row, i, SEED, sym, opl, nut)
    if P is None:
        raise RuntimeError(info)
    return P, info


# ------------------------------------------------------------------ M checks
def m4_hall_reduction(days: int = 60) -> dict:
    P, _ = person(0)
    m = P["model"]
    b = m.base
    u = dict(EI=b.EI_b * 0.85, CI=b.CI_b * 0.85, g=np.zeros(3), gM=0.0, delta=b.delta)
    x = P["x0"].copy()
    xs = [x]
    for d in range(days):
        x, _ = fp.step_day(m, x, u, d, rtol=1e-11, atol=1e-12)
        xs.append(x)
    ref = ph.simulate(b, lambda d: dict(EI=u["EI"], CI=u["CI"]), days, rtol=1e-11, atol=1e-12)
    rel = float(np.max(np.abs(np.array(xs)[:, :5] - ref["x"]) / np.maximum(1e-9, np.abs(ref["x"]))))
    return dict(max_rel_diff=rel, pass_=rel <= 1e-8)


def m5_strength_exact(days: int = 120) -> dict:
    P, _ = person(0)
    m = P["model"]
    b = m.base
    g = np.array([0.6, 1.0, 1.3])
    u = dict(EI=b.EI_b, CI=b.CI_b, g=g, gM=0.0, delta=b.delta)
    x = P["x0"].copy()
    for d in range(days):
        x, _ = fp.step_day(m, x, u, d, rtol=1e-11, atol=1e-12)
    T = g * days / 7.0
    exact = P["S0"] * ((T + m.c) / m.c) ** m.beta
    rel = float(np.max(np.abs(x[fp.I_S] / exact - 1.0)))
    return dict(max_rel_diff=rel, pass_=rel <= 1e-8)


def m6_energy_closure(days: int = 84) -> dict:
    """H > 0 (with f_P != 1): stored energy change equals the integral of EI - EE (augmented ODE)."""
    P, _ = person(0)
    m = P["model"]
    b = m.base
    u = dict(EI=b.EI_b, CI=b.CI_b, E_ex=800.0, g=np.ones(3), gM=1.2, fP=1.15, delta=b.delta)

    def aug(t, y):
        dx, r = fp.rhs(t, y[:-1], u, m, full=True)
        return np.append(dx, u["EI"] - r["EE"])
    y = np.append(P["x0"], 0.0)
    maxres = 0.0
    for d in range(days):
        sol = solve_ivp(aug, (d, d + 1), y, method="RK45", rtol=1e-11, atol=1e-12)
        y = sol.y[:, -1]
        maxres = max(maxres, abs(fp.rhs(d + 1, y[:-1], u, m, full=True)[1]["energy_residual"]))
    closure = fp.stored_energy(y[:-1]) - fp.stored_energy(P["x0"]) - y[-1]
    return dict(closure_kj=float(closure), max_identity_residual=maxres, dM_kg=float(y[fp.I_M] - P["x0"][fp.I_M]),
                pass_=abs(closure) <= 1e-3 and maxres <= 1e-6)


def m7_convergence(days: int = 364) -> dict:
    sym, beh = fixtures()
    P, _ = person(0, sym)
    out = {tol: fe.simulate_world(P, 0, "B", sym, beh, SEED, days=days, rtol=tol, atol=tol * 1e-2) for tol in (1e-9, 1e-11)}
    o1, o2 = out[1e-9]["outcomes"], out[1e-11]["outcomes"]
    rel = max(abs(o1[k] / o2[k] - 1.0) for k in OUTCOMES)
    return dict(max_rel_diff=float(rel), same_event_counts=out[1e-9]["events"] == out[1e-11]["events"],
                status=[out[t]["status"] for t in out], pass_=rel <= 1e-6 and all(out[t]["status"] == "completed" for t in out))


# ------------------------------------------------------------------ B checks and M1-M3 on full runs
def pair(i: int = 0, days: int = 84, sym=None, beh=None, row_over=None):
    s0, b0 = fixtures()
    sym, beh = sym or s0, beh or b0
    P, info = person(i, sym, row_over)
    return P, info, fe.simulate_world(P, i, "A", sym, beh, SEED, days=days, keep_events=True), \
        fe.simulate_world(P, i, "B", sym, beh, SEED, days=days, keep_events=True)


def m123(r: dict) -> dict:
    tr = r["traj"]
    W = tr[:, 0] + tr[:, 1] + 3.7 * tr[:, 2] + tr[:, 3]
    ffm = W - tr[:, 0]
    ok_dom = bool(np.all(np.isfinite(tr)) and np.all(tr[:, [0, 1, 2, 3, 5, 6, 7, 8]] > 0))
    ok_m = bool(np.all(tr[:, 5] <= tr[:, 1]) and np.all(tr[:, 5] <= ffm))
    wk = r["weekly"]
    w_id = max(abs(w["W"] - (w["FM"] + w["FFM"])) for w in wk) if wk else 0.0
    return dict(M1_max_energy_residual=r["diag"]["max_energy_residual"], M1_pass=r["diag"]["max_energy_residual"] <= 1e-6,
                M2_smm_le_lean_le_ffm=ok_m, M2_W_identity_max=w_id, M2_pass=ok_m and w_id <= 1e-9,
                M3_pass=ok_dom and r["diag"]["failure"] is None)


def _week_rows(r, a, b):
    ts = lambda e: str(e.get("measured_at") or e.get("eaten_at") or e.get("consumed_at") or e.get("sleep_start")
                       or e.get("performed_at") or e.get("started_at"))
    return [e for e in r["event_rows"] if a.isoformat() <= ts(e) < b.isoformat()]


def b_checks(days: int = 84) -> dict:
    res = {}
    P, info, A, B = pair(0, days)
    res["M123_A"], res["M123_B"] = m123(A), m123(B)
    # B1 exact reduction: every D = reject, and no item -> identical trajectory and identical event rows
    s, b = fixtures(p_accept=0.0, p_modify=0.0)
    Brej = fe.simulate_world(P, 0, "B", s, b, SEED, days=days, keep_events=True)
    Bnone = fe.simulate_world(P, 0, "B", *fixtures(), SEED, days=days, guidance_fn=lambda *a: [], keep_events=True)
    res["B1"] = dict(reject_hash=Brej["traj_hash"], no_item_hash=Bnone["traj_hash"], A_hash=A["traj_hash"],
                     n_reject_decisions=len(Brej["decisions"]),
                     event_rows_identical=Brej["event_rows"] == A["event_rows"] == Bnone["event_rows"],
                     pass_=Brej["traj_hash"] == A["traj_hash"] == Bnone["traj_hash"] and Brej["event_rows"] == A["event_rows"] == Bnone["event_rows"]
                     and all(d["D"] == "reject" for d in Brej["decisions"]) and len(Brej["decisions"]) > 0)
    # B2 null: J = 0
    s, b = fixtures(J_accept=0.0, J_modify=0.0)
    Bnull = fe.simulate_world(P, 0, "B", s, b, SEED, days=days)
    res["B2"] = dict(pass_=Bnull["traj_hash"] == A["traj_hash"], A_vs_B_mid_differ=A["traj_hash"] != B["traj_hash"])
    # B3 time order
    res["B3"] = dict(leak_A=A["leak_max_seconds"], leak_B=B["leak_max_seconds"], pass_=A["leak_max_seconds"] <= 0 and B["leak_max_seconds"] <= 0)
    # B4 CRN
    A2 = fe.simulate_world(P, 0, "A", *fixtures(), SEED, days=days)
    t7 = fe.bv.T0 + timedelta(days=7)
    w0 = _week_rows(A, fe.bv.T0, t7) == _week_rows(B, fe.bv.T0, t7)
    res["B4"] = dict(A_repeat_identical=A2["traj_hash"] == A["traj_hash"], week0_events_identical=w0, pass_=A2["traj_hash"] == A["traj_hash"] and w0)
    # B6 recommendation -> actual behaviour (R1): records complete + J = 1 vs J = 0 linkage on week-1 items
    res["B6"] = b6_linkage(P, B, days)
    # B7 recorded energy gap (row with a non-zero gap; the demo fixture has none)
    Pg, _, Ag, _ = pair(0, 21, row_over=dict(N_energy_discrepancy=0.06 * 2169.13, N_Emacro_singleday=2169.13))
    meals = [e for e in Ag["event_rows"] if e["table"] == "Meal"]
    gaps = [m["energy_kcal"] - (4 * m["carbs_g"] + 4 * m["protein_g"] + 9 * m["fat_g"]) for m in meals]
    ratio = float(np.sum(gaps) / np.sum([4 * m["carbs_g"] + 4 * m["protein_g"] + 9 * m["fat_g"] for m in meals]))
    res["B7"] = dict(gap_ratio_person=Pg["gap"], gap_ratio_recorded=ratio, max_meal_rounding_err_kcal=Ag["diag"]["gap_err_max_kcal"],
                     pass_=Ag["diag"]["gap_err_max_kcal"] <= 0.9 and abs(ratio - Pg["gap"]) < 1e-3)
    # B8 audit
    res["B8"] = dict(audit="decisions (pi_A, Guidance, D, plan) read only `store`, the mock Insight and the plan; the latent state "
                           "x enters only physiology and the observation layer (reps of performed sets, load category w/S_j); "
                           "item evaluation reads records after the item window and never feeds a decision", pass_=res["B3"]["pass_"])
    res["B9"] = b9_integrity(P, A, B)
    res["B10"] = b10_fixture_label(A, B)
    return res


def b6_linkage(P: dict, B: dict, days: int) -> dict:
    ev = B["item_evaluations"]
    complete = len(ev) == len(B["decisions"]) and all(
        e["D"] in fe.D_CATS and "J" in e and "plan_changed" in e and (e["status"] == "evaluated" or e.get("reason")) for e in ev)
    s1, b1 = fixtures(p_accept=1.0, p_modify=0.0, J_accept=1.0)
    s0, b0 = fixtures(p_accept=1.0, p_modify=0.0, J_accept=0.0)
    B1 = fe.simulate_world(P, 0, "B", s1, b1, SEED, days=14)
    B0 = fe.simulate_world(P, 0, "B", s0, b0, SEED, days=14)
    rows, opposite, nonzero = [], 0, 0
    e0 = {e["item_id"]: e for e in B0["item_evaluations"] if e["week"] == 1}
    for e in (e for e in B1["item_evaluations"] if e["week"] == 1):
        z = e0.get(e["item_id"])
        if z is None or e["status"] != "evaluated" or z["status"] != "evaluated":
            rows.append(dict(item_id=e["item_id"], target_var=e["target_var"], linkage="not_evaluable"))
            continue
        d = e["y"] - z["y"]
        sgn = 1 if e["target"] > e["y_pre"] else -1
        if d * sgn < -1e-12:
            opposite += 1
        if abs(d) > 1e-12:
            nonzero += 1
        rows.append(dict(item_id=e["item_id"], target_var=e["target_var"], y_J1=e["y"], y_J0=z["y"], diff=d, recommended_sign=sgn))
    cats = {}
    for e in ev:
        if e["status"] == "evaluated":
            cats[e["category"]] = cats.get(e["category"], 0) + 1
    return dict(n_items=len(ev), records_complete=complete, week1_linkage=rows, opposite_direction=opposite, nonzero_differences=nonzero,
                categories_B=cats, accepted_not_done=sum(1 for e in ev if e.get("accepted_not_done")),
                rejected_but_done=sum(1 for e in ev if e.get("rejected_but_done")),
                not_evaluable=sum(1 for e in ev if e["status"] != "evaluated"),
                pass_=complete and len(ev) > 0 and opposite == 0 and nonzero > 0)


def b9_integrity(P, A, B) -> dict:
    out = {}
    for r in (A, B):
        n_sess = sum(1 for e in r["event_rows"] if e["table"] == "WorkoutSession")
        n_set = sum(1 for e in r["event_rows"] if e["table"] == "WorkoutSet")
        out[r["world"]] = dict(status=r["status"], days=r["days_completed"], session_rows_recorded=n_sess, set_rows_recorded=n_set, **r["integrity"],
                               ok=r["status"] == "completed" and n_sess == r["integrity"]["sessions_executed"]
                               and n_set == r["integrity"]["set_rows"] == r["integrity"]["sets_planned_executed"])
    # a forced StateError must be reported with its day (not dropped, not clipped)
    real = fp.step_day

    def boom(m, x, u, day, **kw):
        if day == 3:
            raise fp.StateError("forced test failure")
        return real(m, x, u, day, **kw)
    fe.fp.step_day = boom
    try:
        F = fe.simulate_world(P, 0, "A", *fixtures(), SEED, days=14)
    finally:
        fe.fp.step_day = real
    out["forced_failure"] = dict(status=F["status"], failure_day=F["diag"]["failure_day"], days_completed=F["days_completed"])
    out["pass_"] = out["A"]["ok"] and out["B"]["ok"] and F["status"] == "failed" and F["diag"]["failure_day"] == 3 and F["days_completed"] == 3
    return out


def b10_fixture_label(A, B) -> dict:
    lab = all(r["provenance"]["fixture_label"] == FIXTURE and r["gate"]["fixture_label"] == FIXTURE and not r["gate"]["results_reportable"]
              for r in (A, B))
    g = gate_check()
    return dict(outputs_labelled=lab, reference_refused=g["refused"], pass_=lab and g["refused"])


def gate_check() -> dict:
    sym = fe.symbols_from_calibration()
    try:
        fe.run_gate(sym, fe.BehaviourR())
        return dict(refused=False, missing=[])
    except fp.Unidentified as e:
        return dict(refused=True, missing=sym.missing() + fe.BehaviourR().missing(), message=str(e)[:600])


# ------------------------------------------------------------------ C1: connectivity (5 stages per independent variable)
DAYS_C = 56
STAGE_KEYS = ("behaviour", "record", "physiology_input", "state", "outcome")


def _item(tv, direction, mag, unit, **kw):
    return dict(item_id=f"probe-{tv}", domain="probe", target_var=tv, direction=direction, magnitude=mag, unit=unit, valid_days=7,
                constraints=kw.get("constraints", {}), appropriate=True, source="probe_fixture", **({"value": kw["value"]} if "value" in kw else {}))


# actual-behaviour probes: one Guidance-like plan change applied with J = 1 (engine plan machinery, world B), compared with the
# same world with no item (B1: equal to A). Behaviour stage = the executed internal value; record stage = FitGraph rows.
BEHAVIOUR_PROBES = {
    "exercise (type)": [_item("add_ex:barbell_row", "increase", 3, "sets", constraints={"spec": {"load_kg": 40.0, "reps": 10}})],
    "frequency": [_item("sessions_per_week", "increase", 2, "session")],
    "load": [_item("load_bench", "increase", 0.15, "relative"), _item("load_squat", "increase", 0.15, "relative")],
    "sets": [_item("sets_bench", "increase", 2, "sets/session"), _item("sets_squat", "increase", 2, "sets/session")],
    "reps": [_item("reps_ex:barbell_bench_press", "decrease", 4, "reps"), _item("reps_ex:barbell_back_squat", "decrease", 4, "reps")],
    "energy intake": [_item("energy_rel", "increase", 0.15, "relative")],
    "protein (isocaloric)": [_item("protein_g_per_kg", "increase", 2.2, "g/kg")],
    "sleep duration": [_item("bedtime", "increase", 90, "min earlier")],
    "caffeine amount": [_item("caffeine_rel", "increase", 1.0, "relative")],
    "caffeine time": [_item("caffeine_latest_h", "decrease", 12.0, "clock hour")],
}


def _sc(row, cols, f):
    return {**row, **{c: row[c] * f for c in cols}}


ONE_WEEK_PROBES = ("load",)


# initial-human probes: one generator column changed, everything else (and every CRN draw) fixed
INITIAL_PROBES = {
    "sex": lambda r: _other_sex(r),
    "age": lambda r: {**r, "age": float(r["age"]) + 10.0},
    "height": lambda r: {**r, "HE_ht": float(r["HE_ht"]) + 8.0},
    "weight (lean)": lambda r: {**r, "HE_wt": float(r["HE_wt"]) + 5.0},
    "SMM": lambda r: _plus_smm(r, 2.0),
    "FM (weight fixed)": lambda r: {**r, "FM": float(r["FM"]) + 3.0},
    "latent strength": lambda r: _sc(r, [f"latent_e1rm_{l}_kg" for l in fp.LIFTS], 1.15),
    "exercise frequency": lambda r: {**r, "rt_days_label": str(min(7, int("".join(ch for ch in str(r["rt_days_label"]) if ch.isdigit())[0]) + 2))},
    "energy intake (kcal)": lambda r: _sc(r, ["N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday"], 1.25),
    "carbohydrate (isocaloric vs fat)": lambda r: {**r, "N_usual_share_C": r["N_usual_share_C"] + 0.08, "N_usual_share_F": r["N_usual_share_F"] - 0.08},
    "protein (isocaloric vs carbohydrate)": lambda r: {**r, "N_usual_share_P": r["N_usual_share_P"] + 0.06, "N_usual_share_C": r["N_usual_share_C"] - 0.06},
    "fat (isocaloric vs carbohydrate)": lambda r: {**r, "N_usual_share_F": r["N_usual_share_F"] + 0.08, "N_usual_share_C": r["N_usual_share_C"] - 0.08},
    "sleep duration": lambda r: {**r, "SLP_WEEK": float(r["SLP_WEEK"]) - 1.5},
    "caffeine amount": lambda r: {**r, "caf_day_total_mg": float(r["caf_day_total_mg"] or 0.0) * 3.0 + 200.0},
    "caffeine time": lambda r: {**r, "caf_day_events": json.dumps([{"hour": 16.5}])},
}


def _plus_smm(r, d):
    """The engine reads SMM_kg, else SMM_est_provisional_kg (the demo generator fills only the latter)."""
    k = "SMM_kg" if r.get("SMM_kg") is not None and np.isfinite(r["SMM_kg"]) else "SMM_est_provisional_kg"
    return {**r, k: float(r[k]) + d}


def _other_sex(r):
    """Sex changed alone; the generator's sex-specific within-person SDs follow the sex (same split formula)."""
    import p3_005_params as pp3
    s = 3 - int(r["sex"])
    m = population()[2]["by_sex"][str(s)]["N1"]
    s2 = np.diag(np.array(m["resid_cov"]))[:3]
    R = np.array((pp3.VR_SEOUL["M" if s == 1 else "F"]["energy"], *pp3.vr_alr("M" if s == 1 else "F")))
    sw = np.sqrt(s2 * R / (1 + R))
    return {**r, "sex": s, "N_w_sd_logE": sw[0], "N_w_sd_alrC": sw[1], "N_w_sd_alrP": sw[2]}


# declared class of every (independent variable, outcome) pair, written in docs/fg_reset_001_r1_spec.md section 3:
# D direct, I indirect, U structural path with an unidentified parameter, N not reflected (must not transmit)
OUT_C = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift", "e1RM_bench", "e1RM_squat", "e1RM_deadlift")
_ALL_I = "I I I I I I I I I"
DECLARED_INITIAL = {
    "sex": _ALL_I, "age": _ALL_I, "height": "I I I N N N N N N", "weight (lean)": "D I I I I I I I I",
    "SMM": "N N D N N N N N N", "FM (weight fixed)": "D D I N N N N N N", "latent strength": "I I I D D D I I I",
    "exercise frequency": _ALL_I, "energy intake (kcal)": "I I I N N N N N N",
    "carbohydrate (isocaloric vs fat)": "I I I N N N N N N", "protein (isocaloric vs carbohydrate)": "I I U N N N N N N",
    "fat (isocaloric vs carbohydrate)": "I I I N N N N N N", "sleep duration": _ALL_I,
    "caffeine amount": "I I I I I N I I N", "caffeine time": "I I I I I N I I N",
}
DECLARED_BEHAVIOUR = {
    "exercise (type)": "I I D N N N N N N", "frequency": _ALL_I, "load": "I I I D D N D D N", "sets": "I I D D D N I I N",
    "reps": "I I D I I N D D N", "energy intake": "D D D N N N N N N", "protein (isocaloric)": "I I U N N N N N N",
    "sleep duration": _ALL_I, "caffeine amount": "I I I I I N I I N", "caffeine time": "I I I I I N I I N",
}


def c1_agreement(trace: dict) -> dict:
    rows, bad = {}, []
    for grp, decl in (("initial_probes", DECLARED_INITIAL), ("behaviour_probes", DECLARED_BEHAVIOUR)):
        for name, cls in decl.items():
            t = trace[grp].get(name, {})
            if "error" in t or not t:
                rows[f"{grp}:{name}"] = dict(error=t.get("error", "missing"))
                bad.append((grp, name, "probe error"))
                continue
            seen = {k: k in t["outcome"] for k in OUT_C[:6]}
            seen.update({f"e1RM_{l}": l in t["e1rm_record"] for l in fp.LIFTS})
            r = {}
            for o, c in zip(OUT_C, cls.split()):
                ok = (not seen[o]) if c == "N" else seen[o]
                r[o] = f"{c}:{'transmitted' if seen[o] else 'none'}:{'agree' if ok else 'DISAGREE'}"
                if not ok:
                    bad.append((grp, name, o, c))
            rows[f"{grp}:{name}"] = r
    return dict(table=rows, disagreements=bad, pass_=not bad)


def _diff_rows(a, b, tables=None):
    out = {}
    for t in ("WorkoutSession", "WorkoutSet", "Meal", "SleepRecord", "CaffeineIntake", "BodyMeasurement"):
        ra = [e for e in a["event_rows"] if e["table"] == t]
        rb = [e for e in b["event_rows"] if e["table"] == t]
        if ra != rb:
            out[t] = (len(ra), len(rb))
    return out


def _trace(base: dict, pert: dict) -> dict:
    beh_keys = ("EI_kcal", "sessions", "V_bench", "V_squat", "V_deadlift", "wbar_load", "rir_bar", "protein_g_per_kg_7d", "sleep_h")
    beh = sorted({k for wa, wb in zip(base["weekly"], pert["weekly"]) for k in beh_keys if wa.get(k) != wb.get(k)})
    rec = _diff_rows(base, pert)
    ui = sorted({k for ua, ub in zip(base["u_log"], pert["u_log"]) for k in ua if ua[k] != ub[k]})
    names = ("F", "L", "G", "ECF", "AT", "M", "S_b", "S_s", "S_d", "T_b", "T_s", "T_d", "T_M")
    n = min(len(base["traj"]), len(pert["traj"]))
    dx = np.max(np.abs(base["traj"][:n] - pert["traj"][:n]), axis=0)
    st = [names[j] for j in range(len(names)) if dx[j] > 1e-12]
    od = {k: pert["outcomes"][k] - base["outcomes"][k] for k in OUTCOMES}
    e1 = {l: (base["primary_e1rm"][l]["value"], pert["primary_e1rm"][l]["value"], pert["primary_e1rm"][l]["status"]) for l in fp.LIFTS}
    return dict(behaviour=beh, record=rec, physiology_input=ui, state=st,
                outcome={k: v for k, v in od.items() if abs(v) > 1e-12},
                e1rm_record={l: v for l, v in e1.items() if v[0] != v[1]})


def connectivity() -> dict:
    sym, _ = fixtures()
    probe_beh = fixtures(p_accept=1.0, p_modify=0.0, J_accept=1.0)[1]
    P, _ = person(0, sym)
    base_B = fe.simulate_world(P, 0, "B", sym, probe_beh, SEED, days=DAYS_C, guidance_fn=lambda *a: [], keep_events=True)
    out = dict(behaviour_probes={}, initial_probes={}, note="probe values are engineering perturbations; only presence of "
               "transmission is read, never its size")
    for name, items in BEHAVIOUR_PROBES.items():
        once = name in ONE_WEEK_PROBES          # a relative load change compounds on the recorded load every session
        r = fe.simulate_world(P, 0, "B", sym, probe_beh, SEED, days=DAYS_C, keep_events=True,
                              guidance_fn=lambda I, st, now, wk, ps, its=items, once=once: copy.deepcopy(
                                  [dict(it, item_id=f"{it['item_id']}-w{wk}") for it in its] if (wk == 1 or not once) else []))
        out["behaviour_probes"][name] = _trace(base_B, r)
    base_A = fe.simulate_world(P, 0, "A", sym, probe_beh, SEED, days=DAYS_C, keep_events=True)
    for name, fn in INITIAL_PROBES.items():
        try:
            Pp, info = person(0, sym, row_fn=fn)
            r = fe.simulate_world(Pp, 0, "A", sym, probe_beh, SEED, days=DAYS_C, keep_events=True)
            out["initial_probes"][name] = dict(_trace(base_A, r), setup_changed=sorted(
                k for k in ("EI_b", "E_u_kcal", "delta_total", "delta_base", "K", "L0", "M0", "beta", "c", "S0") if _neq(info.get(k), _BASE_INFO(sym).get(k))))
        except Exception as e:                    # a probe the generator columns cannot express is reported, not hidden
            out["initial_probes"][name] = dict(error=f"{type(e).__name__}: {e}"[:200])
    return out


def _neq(a, b):
    try:
        return not np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=0)
    except (TypeError, ValueError):
        return a != b


_BI = {}


def _BASE_INFO(sym):
    if "i" not in _BI:
        _BI["i"] = person(0, sym)[1]
    return _BI["i"]


# ------------------------------------------------------------------ N checks (intake)
def n_checks() -> dict:
    sym, beh = fixtures()
    P0, i0 = person(0, sym)
    P1, i1 = person(0, sym, row_fn=INITIAL_PROBES["energy intake (kcal)"])
    A0 = fe.simulate_world(P0, 0, "A", sym, beh, SEED, days=28)
    A1 = fe.simulate_world(P1, 0, "A", sym, beh, SEED, days=28)
    rec = lambda r: float(np.mean([u["EI"] for u in r["u_log"]]) / fe.KCAL)
    n1 = dict(E_u=(i0["E_u_kcal"], i1["E_u_kcal"]), EI_b_kj=(i0["EI_b"], i1["EI_b"]), mean_daily_EI_kcal=(rec(A0), rec(A1)),
              pal_x_rmr_kcal=(i0["pal_x_rmr_kcal"], i1["pal_x_rmr_kcal"]),
              pass_=i1["E_u_kcal"] > i0["E_u_kcal"] and i1["EI_b"] > i0["EI_b"] and rec(A1) > rec(A0)
              and A0["u_log"][0]["EI"] != A1["u_log"][0]["EI"])
    # N2: isocaloric C -> P swap vs total energy change (input level, day 0..27)
    P2, _ = person(0, sym, row_fn=INITIAL_PROBES["protein (isocaloric vs carbohydrate)"])
    A2 = fe.simulate_world(P2, 0, "A", sym, beh, SEED, days=28)
    same_EI = all(abs(a["EI"] - b["EI"]) < 1e-9 for a, b in zip(A0["u_log"], A2["u_log"]))
    ci_diff = any(abs(a["CI"] - b["CI"]) > 1e-9 for a, b in zip(A0["u_log"], A2["u_log"]))
    fp_diff = any(a["fP"] != b["fP"] for a, b in zip(A0["u_log"], A2["u_log"]))
    ei_diff = any(abs(a["EI"] - b["EI"]) > 1e-9 for a, b in zip(A0["u_log"], A1["u_log"]))
    n2 = dict(isocaloric_EI_identical=same_EI, isocaloric_CI_differs=ci_diff, isocaloric_fP_differs=fp_diff, energy_change_EI_differs=ei_diff,
              pass_=same_EI and ci_diff and fp_diff and ei_diff)
    # N3: habitual exercise energy removed once from delta, then added per session
    lin = abs(i0["delta_base"] - (i0["delta_total"] - i0["E_ex_ref_kj_per_day"] / i0["BW0"])) / abs(i0["delta_total"])
    A3 = fe.simulate_world(P0, 0, "A", sym, beh, SEED, days=84)
    mean_ex = float(np.mean([u["E_ex"] for u in A3["u_log"]]))
    n3 = dict(delta_identity_rel_err=lin, E_ex_ref_kj_d=i0["E_ex_ref_kj_per_day"], mean_simulated_E_ex_kj_d=mean_ex,
              ratio=mean_ex / i0["E_ex_ref_kj_per_day"] if i0["E_ex_ref_kj_per_day"] else None, pass_=lin <= 1e-12)
    return dict(N1=n1, N2=n2, N3=n3)


def main() -> int:
    t0 = time.time()
    out = dict(note=FIXTURE, gate=gate_check())
    for k, f in (("M4", m4_hall_reduction), ("M5", m5_strength_exact), ("M6", m6_energy_closure), ("M7", m7_convergence)):
        out[k] = f()
        print(k, out[k])
    out.update(b_checks())
    for k in ("M123_A", "M123_B", "B1", "B2", "B3", "B4", "B6", "B7", "B8", "B9", "B10"):
        print(k, json.dumps(out[k], default=str)[:600])
    out.update(n_checks())
    for k in ("N1", "N2", "N3"):
        print(k, out[k])
    out["C1_trace"] = connectivity()
    out["C1"] = c1_agreement(out["C1_trace"])
    print("C1 pass", out["C1"]["pass_"], "disagreements", len(out["C1"]["disagreements"]))
    for d in out["C1"]["disagreements"]:
        print("  ", d)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("seconds", out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
