"""FG-RESET-001-R4 estimation (docs/fg_reset_001_r4_prereg.md R4-2, R4-3). Output: calibration/fg_r4_estimates.json.

  R4-2  psi_A   R3 Monte Carlo (same population, 26 weeks, pooled Krukowski + Suzuki Delta N) re-run with the content-dependent
                rule 'discrepancy' (recorded sessions/week vs own planned frequency)
  R4-3  J_P     PROMISS (Grasso 2022): existing protein function run in the trial condition; mean difference and share at
                >= 1.2 g/kg; (a) minimum 1.2 as the target, (b) reference: J_eff and the trial's effective target T jointly
Only literature values and the unrestricted demo population are used.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r3_estimate as r3  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

OUT = os.path.join(fe.ROOT, "calibration", "fg_r4_estimates.json")
PROMISS = r3.PROMISS
PA, PM, PR = fe.OBA_D


# ------------------------------------------------------------------ R4-2 psi_A
def psi_block(n: int = 300) -> dict:
    obs = r3.dN_obs()
    ref = r3.fit_psi("discrepancy", obs["pooled"], n)
    lo = r3.fit_psi("discrepancy", obs["pooled"] - 1.959964 * obs["pooled_se"], n)
    hi = r3.fit_psi("discrepancy", obs["pooled"] + 1.959964 * obs["pooled_se"], n)
    # constrained least squares on [0, 1]: if psi = 1 stays below the observation, the estimate is the boundary psi = 1
    est = ref["psi"] if ref["reproducible"] else 1.0
    return dict(observed=obs, rule="discrepancy (recorded sessions/week vs own planned frequency min(7, n0/p_exec))",
                fit=dict(ref, psi_reference=est, method="argmin_psi in [0,1] (dN(psi) - 0.610)^2" + ("" if ref["reproducible"] else
                         "; boundary: not reproducible (dN at psi = 1 below the observation)")), bounds=dict(lo=lo["psi"], hi=hi["psi"], hi_reproducible=hi["reproducible"], dN_at_psi1=ref["dN_at_psi1"]),
                R3=dict(rule="any", psi=json.load(open(fe.R3_EST))["psi_A"]["R3_rule"]["psi"]),
                sleep=dict(status="none (withheld)", R3_scenario="psi_A (frequency calibration transferred)",
                           search="2026-12-09: sleep-feedback RCTs report timing (JMIR mHealth 2022;10:e39150), a 16-person pilot; "
                                  "no duration estimate of feedback alone"))


# ------------------------------------------------------------------ R4-3 J_P
SIG = (PROMISS["target"] - PROMISS["base"]) / norm.ppf(1 - PROMISS["reach"][1])      # control share at >= 1.2 -> spread
_X = np.linspace(PROMISS["base"] - 8 * SIG, PROMISS["base"] + 8 * SIG, 40001)
_W = norm.pdf(_X, PROMISS["base"], SIG)
_W = _W / _W.sum()


def kernel(J_eff: float, dec: str = "oba") -> tuple[float, float]:
    """(share whose plan moves, J of those) of the engine kernel with E[J] = J_eff (fe.BehaviourR.kernel)."""
    b = fe.BehaviourR(J_eff_domain=dict(protein=J_eff), decomposition=dec)
    probs, J = b.kernel("protein")
    return float(probs[0] + probs[1]), float(J)


def model(J_eff: float, T: float, dec: str = "oba") -> dict:
    """Existing function: y = max(x, (1 - J) x + J T) for a mover ('increase' item: the target is a lower bound), y = x otherwise."""
    a, J = kernel(J_eff, dec)
    y = _X + J * np.clip(T - _X, 0.0, None)
    dP = a * float((_W * (y - _X)).sum())
    c = PROMISS["target"]
    reach_ctrl = float(_W[_X >= c].sum())
    reach = (1 - a) * reach_ctrl + a * float(_W[y >= c - 1e-12].sum())
    return dict(dP=dP, reach=reach, reach_ctrl=reach_ctrl, movers=a, J_mover=J)


def solve_joint(dP_obs: float, reach_obs: float, dec: str = "oba") -> dict | None:
    def T_for(J_eff):
        f = lambda T: model(J_eff, T, dec)["dP"] - dP_obs
        if f(PROMISS["target"]) > 0 or f(40.0) < 0:
            return None
        return brentq(f, PROMISS["target"], 40.0, xtol=1e-6)
    grid = np.linspace(0.01, 1.0, 100)
    res = []
    for j in grid:
        T = T_for(j)
        if T is not None:
            res.append((j, T, model(j, T, dec)["reach"] - reach_obs))
    for (j0, T0, r0), (j1, T1, r1) in zip(res, res[1:]):
        if r0 == 0 or r0 * r1 < 0:
            g = lambda j: model(j, T_for(j), dec)["reach"] - reach_obs
            try:
                j = brentq(g, j0, j1, xtol=1e-6)
            except ValueError:
                continue
            T = T_for(j)
            return dict(J_eff=j, T=T, protein_kcal_per_kg_at_T=4 * T, **model(j, T, dec))
    return dict(J_eff=None, T=None, note="no (J_eff, T >= 1.2) reproduces both observations", scan=[(float(a), float(b), float(c)) for a, b, c in res[::10]])


def jp_block() -> dict:
    c, base = PROMISS["target"], PROMISS["base"]
    dP_obs, reach_obs = PROMISS["diff"], PROMISS["reach"][0]
    # (a) minimum as everyone's target
    a = {}
    for dec in ("oba", "all_accept", "all_or_none"):
        m1 = model(1.0, c, dec)
        try:
            j_reach = brentq(lambda j: model(j, c, dec)["reach"] - reach_obs, 1e-6, 1.0)
        except ValueError:
            j_reach = None
        a[dec] = dict(dP_at_J1=m1["dP"], reach_at_J1=m1["reach"], J_from_mean=None if m1["dP"] < dP_obs else
                      brentq(lambda j: model(j, c, dec)["dP"] - dP_obs, 1e-6, 1.0), J_from_reach=j_reach,
                      reach_at_J_from_mean_bound=m1["reach"])
    joint = {dec: solve_joint(dP_obs, reach_obs, dec) for dec in ("oba", "all_accept", "all_or_none")}
    # deviation from the prereg (recorded): under the Oba split the only joint solution is J -> 0 with T ~ 9 g/kg (protein energy
    # alone ~ 38 kcal/kg/d, more than total intake), i.e. no feasible target; the two other existing decompositions reproduce both
    # observations with feasible T. They are not distinguishable from these data. Reference: all_or_none (PROMISS advice included
    # protein-enriched products, an on/off adoption); all_accept is the alternative.
    ref_dec = "all_or_none"
    ref = joint[ref_dec]
    ci = {k: solve_joint(v, reach_obs, ref_dec) for k, v in (("dP_lo", PROMISS["ci"][0]), ("dP_hi", PROMISS["ci"][1]))}
    alt = {k: v for k, v in joint.items() if k != ref_dec}
    Js = [v["J_eff"] for v in [ref, *ci.values(), joint["all_accept"]] if v and v.get("J_eff") is not None]
    return dict(data=dict(base=base, target_min=c, diff=dP_obs, diff_ci=PROMISS["ci"], reach_advice=reach_obs, reach_control=PROMISS["reach"][1],
                          src=PROMISS["src"]),
                spread=dict(sigma=SIG, rule="control share >= 1.2 (0.10) under Normal(0.84, sigma); within-person noise not separated (transfer)"),
                minimum_as_target=a, reference=dict(ref, decomposition=ref_dec), ci_mean=ci, decompositions=alt,
                oba_feasible=False, deviation="prereg reference kernel 'oba' has no feasible joint solution; reference decomposition "
                                              "for protein = all_or_none, all_accept as alternative (not identifiable from mean + reach)",
                J_P=ref["J_eff"], range=[min(Js), max(Js)] if Js else None, R3=dict(J=1.0, status="boundary scenario"),
                note="T is the trial's effective target ('>= 1.2'; individual targets not reported): study-specific, not transferred")


def main():
    out = dict(schema="fg_reset_001.r4", prereg="docs/fg_reset_001_r4_prereg.md", psi_A=psi_block(), J_protein=jp_block())
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "jp":
        print(json.dumps(jp_block(), indent=1, default=str))
    else:
        print(json.dumps(main(), indent=1, default=str)[:6000])
