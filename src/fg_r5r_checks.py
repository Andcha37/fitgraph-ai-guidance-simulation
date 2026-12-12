"""FG-RESET-001-R5 supplementary checks and pilot (docs/fg_reset_001_r5_prereg_rev.md R5r-6).

The R4 / first-pass R5 check functions are re-run unchanged on the R5r reference; worlds 0 / A / B per domain; pilot of
10 pairs x 364 days (same persons / seed / CRN): R5 first pass vs R5r, each R5r change alone on R5, ranges of the changed
quantities. Outputs: calibration/fg_r5r_checks.json, calibration/fg_r5r_pilot.json. Mock Guidance; not FitGraph user effects.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r4_checks as c4  # noqa: E402
import fg_r5_checks as c5  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

ROOT = fe.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_r5r_checks.json")
OUT_PILOT = os.path.join(ROOT, "calibration", "fg_r5r_pilot.json")
J = c4.J


@contextlib.contextmanager
def r5r_in_r4_checks():
    old = c4.fe
    c4.fe = types.SimpleNamespace(**{k: getattr(fe, k) for k in dir(fe) if not k.startswith("__")})
    c4.fe.r4_reference = fe.r5r_reference
    try:
        yield
    finally:
        c4.fe = old


def pilot_sets():
    r = json.load(open(fe.R5R_EST))
    Js, ps, je = r["J_sessions"], r["psi_A"], r["nutrition"]["J_E"]
    single = {   # each R5r change alone on the R5 first-pass reference
        f"J_sessions indirect {Js['J_sessions']:.2f} (sessions only)": dict(J_eff_domain=dict(sessions=Js["J_sessions"])),
        f"J_content = J_sessions {Js['J_sessions']:.2f}": dict(J_eff_domain={d: Js["J_sessions"] for d in ("sets", "load", "reps", "exercise")}),
        f"J_E joint GLS {je['value']:.3f}": dict(J_eff_domain=dict(energy=je["value"])),
        f"psi_A GLS {ps['psi_A']:.2f} (= first pass)": dict(psi_A=ps["psi_A"]),
    }
    rng = {      # ranges of the changed quantities, on the R5r reference
        f"psi_A lower end {ps['ci'][0]:.2f}": dict(psi_A=ps["ci"][0]),
        "J_sessions = 0 (lower end)": dict(J_eff_domain=dict(sessions=0.0)),
        f"J_sessions = R4 0.580": dict(J_eff_domain=dict(sessions=0.5804)),
        "J_sessions = 1 (upper end)": dict(J_eff_domain=dict(sessions=1.0)),
        "J_content = 0": dict(J_content=0.0),
        f"J_E CALERIE 6-24 mo {je['points']['CALERIE_6_24'][0]:.3f}": dict(J_eff_domain=dict(energy=je["points"]["CALERIE_6_24"][0])),
        f"J_E SMART PDA+FB {je['points']['SMART_FB_6mo'][0]:.3f}": dict(J_eff_domain=dict(energy=min(1.0, je["points"]["SMART_FB_6mo"][0]))),
    }
    return single, rng


def pilot() -> dict:
    t0 = time.time()
    out = dict(guidance="mock_test_only (rule-based mock; not LLM Guidance; not the main experiment)",
               population="unrestricted synthetic demo population + synthetic nutrition fixture", days=fe.DAYS,
               note="model output under literature-synthesis parameters; not an effect of FitGraph on real users")
    s5, b5 = fe.r5_reference()
    sr, br = fe.r5r_reference()
    out["gate_R5r"] = fe.run_gate(sr, br)
    out["R5_first_pass_rerun"] = c4.scenario(s5, b5)
    out["R5r_reference"] = c4.scenario(sr, br)
    single, rng = pilot_sets()
    out["single_change_on_R5"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*fe.r5_reference(**o))) for n, o in single.items()}
    out["range_R5r"] = {n: dict(override={k: str(v) for k, v in o.items()}, **c4.scenario(*fe.r5r_reference(**o))) for n, o in rng.items()}
    out["worlds_0_A_B_364d"] = c5.worlds(sr, br, n=12, days=fe.DAYS)
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT_PILOT, "w"), indent=1, default=J)
    return out


def main():
    t0 = time.time()
    with r5r_in_r4_checks():
        reg = c4.regression()
        res = dict(R5r_regression=reg, trace_sleep_caffeine=c4.trace_sleep_caffeine(), replay=c4.replay(), sample=c4.sample())
    sr, br = fe.r5r_reference()
    res["R5r_regression"]["reference"] = dict(pi_A_rule=br.pi_A_rule, psi_A=br.psi_A, psi_A_sleep=br.psi_A_sleep, iso_compensation=br.iso_compensation,
                                              J_eff_domain=br.J_eff_domain, decomposition_domain=br.decomposition_domain, status=br.status)
    res["worlds_0_A_B"] = c5.worlds(sr, br)
    for k, f in (("db_shacl", "shacl.json"), ("db_reconcile", "reconcile.json")):     # fg_reset_shacl.py export_r5r / validate / reconcile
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
        print(json.dumps(dict(R5r=p["R5r_reference"]["B_minus_A"], R5=p["R5_first_pass_rerun"]["B_minus_A"], sec=p["seconds"]), indent=1, default=str))
    else:
        r = main()
        print(json.dumps({k: r[k] for k in ("R5r_regression",)}, indent=1, default=J)[:6000])
