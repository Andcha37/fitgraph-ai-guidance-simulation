"""FG-P5-004 V6 numerical convergence and stability (docs/validation_p3_007_prereg.md section 3).

52-week reference person (demo population seed 20261207, person 0, FG-P5-004 reference, mid, worlds A and B):
  (a) solver tolerance: step_day rtol 1e-6 / atol 1e-8 against the engine default 1e-9 / 1e-11;
  (b) step size: each day integrated as two half-day solves (same daily inputs) against one daily solve.
Pass: max relative difference over the 13 final states <= 1e-4 (a) and <= 1e-3 (b). Discrete decisions (RIR, loads)
depend on the latent state, so a difference can be amplified by a discrete switch; that is reported, not hidden.
Output: calibration/p5_004_numerics.json (no restricted data; synthetic demo person).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import pilot_engine as pe  # noqa: E402
import system_v3 as s3  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "p5_004_numerics.json")
_STEP = s3.step_day


def _loose(m, x, u, day, rtol=1e-9, atol=1e-11):
    return _STEP(m, x, u, day, rtol=1e-6, atol=1e-8)


def _half(m, x, u, day, rtol=1e-9, atol=1e-11):
    from scipy.integrate import solve_ivp
    sol = solve_ivp(s3.rhs, (day, day + 0.5), x, method="RK45", rtol=rtol, atol=atol, args=(u, m))
    xm = sol.y[:, -1]
    sol = solve_ivp(s3.rhs, (day + 0.5, day + 1.0), xm, method="RK45", rtol=rtol, atol=atol, args=(u, m))
    xn = sol.y[:, -1]
    _, r = s3.rhs(day + 1.0, xn, u, m, full=True)
    return xn, dict(EE=r["EE"], BW=r["BW"], H=r["H"], energy_residual=r["energy_residual"], R=xn[s3.I_L] - xn[s3.I_M], p=r["p"])


def run(step, world):
    s3.step_day = step
    try:
        seed = 20261207
        pop = pe.demo_population(10, seed)
        opl = json.load(open(pe.OPL))["fits"]
        lat = json.load(open(pe.LAT))
        zr = pe.residual_ranks(pop, opl)
        po, bo = pe.p5_004_configs()
        cfg, bp = pe.PhysioConfig(tau_M=26.0, **po), bv.params_for("mid", **bo)
        P, _ = pe.setup_person(pop.iloc[0].to_dict(), 0, cfg, bp, seed, zr[0], opl, lat)
        r = pe.simulate_world(P, 0, world, bp, cfg, seed)
        n_sets = sum(w["sessions"] for w in r["weekly"])        # executed sessions (discrete path)
        return np.asarray(r["x_final"], float), r["diag"]["max_energy_residual"], n_sets
    finally:
        s3.step_day = _STEP


def main() -> int:
    out = {}
    for world in ("A", "B"):
        x0, e0, n0 = run(_STEP, world)
        res = {}
        for name, step, tol in (("rtol_1e-6", _loose, 1e-4), ("half_day", _half, 1e-3)):
            x, e, n = run(step, world)
            rel = np.abs(x - x0) / np.maximum(np.abs(x0), 1e-12)
            res[name] = dict(max_rel_diff=float(rel.max()), argmax_state=int(rel.argmax()), pass_=bool(rel.max() <= tol), tol=tol,
                             max_energy_residual=e, same_sessions=bool(n == n0))
        out[world] = dict(reference_energy_residual=e0, **res)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
