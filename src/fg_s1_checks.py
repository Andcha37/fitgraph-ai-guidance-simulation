"""FG-RESET-001 pre-main step 1 (S1) checks and pilot (docs/fg_reset_001_s1_prereg.md S1-6, S1-7).

Checks: integral mean vs quadrature; revision transition probabilities and bounds of the planned frequency; condition 0
unchanged vs R5r; B without Guidance items == A (same Analytics function); literature reproduction; comparison with R5r;
the R4 / R5 / R5r check suite re-run on the S1 reference; DB + SHACL results (fg_reset_shacl.py export_s1).
Pilot: the same 10 pairs x 364 days as R4 / R5 / R5r. Outputs: calibration/fg_s1_checks.json, calibration/fg_s1_pilot.json.
Mock Guidance; not FitGraph user effects; not the main experiment.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r3_checks as c3  # noqa: E402
import fg_r4_checks as c4  # noqa: E402
import fg_r5_checks as c5  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_s1_estimate as es  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_s1_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_s1_pilot.json")
J = c4.J


@contextlib.contextmanager
def s1_in_r4_checks():
    old = c4.fe
    c4.fe = types.SimpleNamespace(**{k: getattr(fe, k) for k in dir(fe) if not k.startswith("__")})
    c4.fe.r4_reference = fe.s1_reference
    try:
        yield
    finally:
        c4.fe = old


def transition_check(est) -> dict:
    rv = est["revision"]["reference"]
    p = bv.BehaviourParamsV2(theta_up=rv["theta_up"], theta_down=rv["theta_down"])
    bad = []
    for n in np.arange(1.0, 8.76, 0.25):
        for s4 in np.arange(0.0, 7.01, 0.25):
            up, st, dn = bv.revision_probs(float(n), float(s4), p)
            if min(up, st, dn) < -1e-12 or max(up, st, dn) > 1 + 1e-12 or abs(up + st + dn - 1) > 1e-12:
                bad.append((n, s4, up, st, dn))
    return dict(cells=int(len(np.arange(1.0, 8.76, 0.25)) * len(np.arange(0.0, 7.01, 0.25))), violations=bad, ok=not bad)


def bounds_and_identity(n=8, days=364, over=None) -> dict:
    """Planned frequency path in A / B stays in [1, max(7, n_0)]; world 0 identical to R5r; B with no items identical to A."""
    s1, b1 = fe.s1_reference(**(over or {}))
    sr, br = fe.r5r_reference()
    rows, same0, sameBA, fails = [], [], [], []
    for i in range(n):
        P, info = c3.setup(i, s1, b1, n=n)
        if P is None:
            fails.append(dict(idx=i, failure=info.get("failure")))
            continue
        RA = fe.simulate_world(P, i, "A", s1, b1, c5.SEED, days=days)
        RB = fe.simulate_world(P, i, "B", s1, b1, c5.SEED, days=days)
        RBe = fe.simulate_world(P, i, "B", s1, b1, c5.SEED, days=days, guidance_fn=lambda *a: [])
        R0 = fe.simulate_world(P, i, "0", s1, b1, c5.SEED, days=days)
        P5, _ = c3.setup(i, sr, br, n=n)
        R05 = fe.simulate_world(P5, i, "0", sr, br, c5.SEED, days=days)
        n0 = P["traits"].n_plan_mean
        for w, R in (("A", RA), ("B", RB)):
            path = [wk["n_plan_std"] for wk in R["weekly"]]
            rows.append(dict(idx=i, world=w, n0=n0, min=min(path), max=max(path), last=path[-1], ups=sum(b > a for a, b in zip(path, path[1:])),
                             downs=sum(b < a for a, b in zip(path, path[1:])), in_bounds=min(path) >= 1.0 and max(path) <= max(7.0, n0)))
        same0.append(R0["traj_hash"] == R05["traj_hash"])
        sameBA.append(RBe["traj_hash"] == RA["traj_hash"])
    return dict(paths=rows, all_in_bounds=all(r["in_bounds"] for r in rows), world0_equal_R5r=all(same0), n_world0=len(same0),
                B_without_items_equal_A=all(sameBA), n_BA=len(sameBA), failures=fails,
                note="n_0 = n0 / p_exec can exceed 7 (R5r); the revision never raises above 7 and never lowers below 1")


def reproduction(est) -> dict:
    rv, en = est["revision"], est["energy"]
    ref = rv["reference"]
    cal = en["calerie"]["reference"]
    k = en["kappa"]
    return dict(
        direct_RT=dict(suzuki=dict(observed=ref["observed"]["suzuki"], S1=ref["fitted"]["suzuki"], R5r=rv["R5r"]["fitted"]["suzuki"]),
                       gavanda=dict(observed=ref["observed"]["gavanda"], S1=ref["fitted"]["gavanda"], R5r=rv["R5r"]["fitted"]["gavanda"])),
        calerie=dict(intervals=["0-6", "6-12", "12-18", "18-24"], observed=cal["observed"], fitted=cal["fitted"],
                     R5r_digitised=en["calerie"]["old_R5r_digitised"]["values"]),
        guidance_energy=dict(SMART=dict(observed=k["observations"]["SMART_FB_minus_PDA_6mo"]["y"], fitted=k["fitted"]["SMART"]),
                             SMARTER=dict(observed=k["observations"]["SMARTER_SMFB_minus_SM_12mo"]["y"], fitted=k["fitted"]["SMARTER"])),
        compare_R5r=dict(psi_A=(rv["R5r"]["psi_A"], ref["psi_A"]), theta=(None, (ref["theta_up"], ref["theta_down"])),
                         J_E=dict(R5r_constant=en["R5r"]["J_E"], S1_path=k["J_E_G_path"], S1_mean_0_12=k["mean_0_12"])))


def pilot_sets(est):
    rv, en = est["revision"], est["energy"]
    ref = rv["reference"]
    enr = en["reference"]
    Jt = lambda kap, sh=enr: dict(energy=dict(kappa=float(kap), r_inf=float(sh["r_inf"]), tau_m=float(sh["tau_m"])))
    single = {   # each S1 change alone on R5r
        f"plan revision only (psi {ref['psi_A']}, theta {ref['theta_up']}/{ref['theta_down']})":
            ("r5r", dict(psi_A=ref["psi_A"], pi_A_rule="revision", theta_up=ref["theta_up"], theta_down=ref["theta_down"], pi_A_coast=False)),
        f"J_E(t) only (kappa {enr['kappa']:.3f})": ("s1", dict(psi_A=rv["R5r"]["psi_A"], pi_A_rule="exec_gap", theta_up=0.0, theta_down=0.0, pi_A_coast=True)),
    }
    rng = {}
    prof = ref.get("profiles", {})
    for name in ("theta", "psi_A"):
        if name in prof:
            lo, hi = prof[name]["set"]
            for tag, v in (("lower", lo), ("upper", hi)):
                o = dict(theta_up=v, theta_down=v) if name == "theta" else dict(psi_A=v)
                rng[f"{name} profile {tag} end {v}"] = ("s1", o)
    for tag, c in rv["unconstrained"]["delta_set_corners"].items():
        rng[f"unconstrained corner {tag} (psi {c[0]}, up {c[1]}, down {c[2]})"] = ("s1", dict(psi_A=c[0], theta_up=c[1], theta_down=c[2]))
    rng["J_content = 0.80 (Phys-Can transfer scenario)"] = ("s1", dict(J_content=0.80))
    rng["J_content = 0"] = ("s1", dict(J_content=0.0))
    rng["J_E rho = 0"] = ("s1", dict(J_time=Jt(en["kappa_sensitivity"]["rho_0"]["kappa"], en["calerie"]["sensitivity"]["rho_0"])))
    rng["J_E AL-adjusted"] = ("s1", dict(J_time=Jt(en["kappa_sensitivity"]["AL_adjusted"]["kappa"], en["calerie"]["sensitivity"]["AL_adjusted"])))
    rng[f"kappa lower end {en['kappa']['ci'][0]:.3f}"] = ("s1", dict(J_time=Jt(en["kappa"]["ci"][0])))
    rng[f"kappa upper end {en['kappa']['ci'][1]:.3f}"] = ("s1", dict(J_time=Jt(en["kappa"]["ci"][1])))
    rng["J_E R5r constant 0.509 (whole-intervention level)"] = ("s1", dict(J_time={}))
    return single, rng


def _ref(kind, o):
    return fe.r5r_reference(**o) if kind == "r5r" else fe.s1_reference(**o)


def pilot() -> dict:
    t0 = time.time()
    est = json.load(open(fe.S1_EST))
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS,
               note="model output under literature-synthesis parameters; not an effect of FitGraph on real users")
    sr, br = fe.r5r_reference()
    s1, b1 = fe.s1_reference()
    out["gate_S1"] = fe.run_gate(s1, b1)
    out["R5r_rerun"] = c4.scenario(sr, br)
    out["S1_reference"] = c4.scenario(s1, b1)
    single, rng = pilot_sets(est)
    out["single_change_on_R5r"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*_ref(kd, o))) for n, (kd, o) in single.items()}
    out["range_S1"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*_ref(kd, o))) for n, (kd, o) in rng.items()}
    out["worlds_0_A_B_364d"] = c5.worlds(s1, b1, n=12, days=fe.DAYS)
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=J)
    return out


def main():
    t0 = time.time()
    est = json.load(open(fe.S1_EST))
    res = dict(quadrature_max_abs_diff=es.quad_check(est["energy"]["calerie"]["reference"]), transitions=transition_check(est),
               bounds_identity=bounds_and_identity(), reproduction=reproduction(est),
               bounds_identity_revision_on=bounds_and_identity(over=dict(theta_up=1.0, theta_down=1.0)))
    with s1_in_r4_checks():
        reg = c4.regression()
        res.update(S1_regression=reg, trace_sleep_caffeine=c4.trace_sleep_caffeine(), replay=c4.replay(), sample=c4.sample())
    s1, b1 = fe.s1_reference()
    res["S1_regression"]["reference"] = dict(pi_A_rule=b1.pi_A_rule, psi_A=b1.psi_A, theta_up=b1.theta_up, theta_down=b1.theta_down,
                                             pi_A_coast=b1.pi_A_coast, J_time=b1.J_time, J_eff_domain=b1.J_eff_domain, status=b1.status)
    res["worlds_0_A_B"] = c5.worlds(s1, b1)
    for k, f in (("db_shacl", "shacl.json"), ("db_reconcile", "reconcile.json")):     # fg_reset_shacl.py export_s1 / validate / reconcile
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
        print(json.dumps(dict(S1=p["S1_reference"]["B_minus_A"], R5r=p["R5r_rerun"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    else:
        r = main()
        print(json.dumps({k: r[k] for k in ("quadrature_max_abs_diff", "transitions", "reproduction")}, indent=1, default=J)[:6000])
        for k in ("bounds_identity", "bounds_identity_revision_on"):
            print(k, json.dumps({kk: v for kk, v in r[k].items() if kk != "paths"}, default=J))
        print("null_A_equals_B", r["S1_regression"]["null_A_equals_B"], "db", r.get("db_shacl", {}).get("verdict"))
