"""FG-RESET-001 R2: SMM time shape h(T_M) against Roberts 2026, level from Benito 2020 (prereg section 3, R2).

Reference condition (as in p3_005_calibration.REF: Benito 2020 SMM-study person, male, 23.2 y, 79.1 kg, 178.5 cm, fat
18.6 %, SMM/FFM 0.569, PAL 1.55, habitual intake, 3 sessions/week of 20 sets, Compendium 02054). The training is the Benito
dose by definition, so g_M = 1 on every day (T_M = t / 7): the level k_M does not depend on the unidentified V_B.
For each shape parameter (tau_M for 'exp', c_M for 'loglin') k_M is solved with the full 13-state ODE so that the total
SMM change at 10.5 weeks is 1.11 kg; the shape is fitted to the Roberts trajectory as ratios to week 10 at 6/12/20/24/36
weeks (log-ratio least squares; local % -> whole-body SMM only through the ratio); 78 weeks is held out.
Pass (prereg): |held-out ratio error| <= 25 % and a bounded 95 % profile interval (Delta SSE <= 3.84 s2).
Output: calibration/fg_reset_smm_shape.json (published numbers only).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_reset_physio as fp  # noqa: E402
import p3_005_params as pp  # noqa: E402
from energy_baseline import faucon_ecf  # noqa: E402
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "fg_reset_smm_shape.json")
REF = dict(male=True, age=23.2, bw=79.1, height_cm=178.5, fat_frac=0.186, smm_ffm=0.569, pal=1.55, carb_share=0.55,
           sessions=(0, 2, 4), sets_per_session=20, target_kg=1.11, target_week=10.5)
ROBERTS = {6: 5.6, 10: 6.98, 12: 7.5, 20: 8.9, 24: 9.4, 36: 10.5, 78: 12.6}
FIT_WEEKS = (6, 12, 20, 24, 36)
HOLDOUT = 78
TOL = 0.25


def reference(shape: str, par: float, k_M: float, ref: dict = REF):
    bw, F0 = ref["bw"], ref["fat_frac"] * ref["bw"]
    rmr = mifflin_rmr_kcal(ref["male"], bw, ref["height_cm"], ref["age"]) * KCAL
    EI_b = ref["pal"] * rmr
    delta = delta_from_pal(ref["pal"], rmr, bw)
    ECF0 = float(faucon_ecf(ref["male"], bw, ref["height_cm"], ref["age"]))
    base = make_baseline(F0=F0, G0=0.5, ECF0=ECF0, BW0=bw, EI_b=EI_b, CI_b=ref["carb_share"] * EI_b, delta=delta, p=HallParams())
    M0 = ref["smm_ffm"] * (bw - F0)
    m = fp.ModelR(base=base, beta=[0.05] * 3, c=[26.0] * 3, r_M=M0 / base.L0, smm_shape=shape, smm_par=par, k_M=k_M)
    return m, M0, EI_b, delta


def trajectory(shape: str, par: float, k_M: float, weeks, ref: dict = REF, intake_matches_exercise: bool = False) -> dict:
    m, M0, EI_b, delta = reference(shape, par, k_M, ref)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    n_days = int(math.ceil(max(weeks) * 7))
    Ms = [x[fp.I_M]]
    minutes = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
    for day in range(n_days):
        train = (day % 7) in ref["sessions"]
        bw = float(fp.body_weight(x[0], x[1], x[2], x[3]))
        E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
        EI = EI_b + (E_ex if intake_matches_exercise else 0.0)       # R1 diagnostic only: intake raised by the added energy
        u = dict(EI=EI, CI=ref["carb_share"] * EI, E_ex=E_ex, g=np.zeros(3), gM=1.0, delta=delta)
        x, _ = fp.step_day(m, x, u, day)
        Ms.append(x[fp.I_M])
    out = {}
    for w in weeks:
        t = w * 7.0
        lo = int(math.floor(t))
        out[w] = float(Ms[lo] + (Ms[min(lo + 1, n_days)] - Ms[lo]) * (t - lo) - Ms[0])
    return out


def fit_k(shape: str, par: float, ref: dict = REF) -> float:
    return brentq(lambda k: trajectory(shape, par, k, (ref["target_week"],), ref)[ref["target_week"]] - ref["target_kg"],
                  1e-4, 0.5, xtol=1e-10)


def sse(shape: str, par: float):
    k = fit_k(shape, par)
    tr = trajectory(shape, par, k, (6, 10, 12, 20, 24, 36))
    tgt = {w: math.log(ROBERTS[w] / ROBERTS[10]) for w in FIT_WEEKS}
    return sum((math.log(tr[w] / tr[10]) - tgt[w]) ** 2 for w in FIT_WEEKS), k


def profile(shape: str, grid) -> dict:
    rows = [dict(par=float(p), sse=float(sse(shape, float(p))[0])) for p in grid]
    i = int(np.argmin([r["sse"] for r in rows]))
    interior = 0 < i < len(rows) - 1
    lo, hi = rows[max(0, i - 1)]["par"], rows[min(len(rows) - 1, i + 1)]["par"]
    f = lambda lp: sse(shape, math.exp(lp))[0]
    r = minimize_scalar(f, bounds=(math.log(lo), math.log(hi)), method="bounded", options=dict(xatol=1e-4))
    par_hat, sse_min = math.exp(r.x), float(r.fun)
    s2 = sse_min / (len(FIT_WEEKS) - 1)
    crit = sse_min + 3.84 * s2
    g_lo, g_hi = math.log(grid[0]), math.log(grid[-1])

    def edge(a, b):
        return math.exp(brentq(lambda z: f(z) - crit, a, b, xtol=1e-4)) if (f(a) - crit) * (f(b) - crit) < 0 else None
    ci = (edge(g_lo, r.x), edge(r.x, g_hi))
    k_hat = fit_k(shape, par_hat)
    tr = trajectory(shape, par_hat, k_hat, (6, 10, 12, 20, 24, 36, 78))
    pred, obs = tr[78] / tr[10], ROBERTS[78] / ROBERTS[10]
    err = pred / obs - 1.0
    bounded = interior and ci[0] is not None and ci[1] is not None
    return dict(shape=shape, grid=rows, par_hat=par_hat, k_M=k_hat, sse_min=sse_min, residual_var=s2, ci95=ci, bounded=bounded,
                fit_ratio_model={w: tr[w] / tr[10] for w in FIT_WEEKS}, fit_ratio_obs={w: ROBERTS[w] / ROBERTS[10] for w in FIT_WEEKS},
                holdout_78=dict(model=pred, obs=obs, rel_err=err), dM_kg=tr,
                passes=bool(bounded and abs(err) <= TOL))


def r1_diagnostic() -> dict:
    """FG-RESET-001-R1 section 8.1 (post hoc; cannot change the R2 verdict; nothing refitted, 78 weeks not used to fit).
    With the parameters fitted under the pre-registered condition, the 78/10 ratio is recomputed (a) from H alone and
    (b) with intake matching the added exercise energy (no energy deficit from training). The comparison separates the time
    shape from the validation condition; the Roberts participants' intake is not reported, so the condition is not known."""
    r = json.load(open(OUT))
    obs = ROBERTS[78] / ROBERTS[10]
    out = dict(rule="post hoc diagnostic; R2 verdict unchanged (FAIL -> UNIDENTIFIED)", observed_ratio=obs, shapes={})
    for sh, v in r["results"].items():
        par, k = v["par_hat"], v["k_M"]
        H = delta_M_H(sh, par, k)
        m = trajectory(sh, par, k, (10, 78), intake_matches_exercise=True)
        out["shapes"][sh] = dict(par=par, k_M=k, ratio_prereg_condition=v["holdout_78"]["model"],
                                 ratio_H_only=H, rel_err_H_only=H / obs - 1, ratio_intake_matched=m[78] / m[10],
                                 rel_err_intake_matched=m[78] / m[10] / obs - 1,
                                 dM_10_78_intake_matched=[m[10], m[78]])
    out["definition_checks"] = dict(
        local_vs_whole_body="Roberts 2026 reports local muscle size (% change of trained muscles); the model state is whole-body "
                            "SMM. Only ratios are used, which assumes the local and whole-body time shapes are proportional "
                            "(not tested; untrained regions do not grow)",
        energy_condition="pre-registered reference: habitual intake not raised for training (E_ex added to expenditure) -> "
                         "lean balance falls through r_M (L' - H) over 78 weeks; Roberts intake not reported",
        dose_definition="g_M = 1 every day (Benito dose by definition); the ratio is dose-invariant only if the Roberts dose is "
                        "constant over 78 weeks (not reported per phase)",
        pal_double_count="PAL 1.55 is the reference person's habitual PAL without training; E_ex is new expenditure, so it is "
                         "not counted twice. Whether the participants ate more is the open condition")
    json.dump(out, open(os.path.join(ROOT, "calibration", "fg_reset_r1_smm_diagnostic.json"), "w"), indent=1, default=float)
    return out


def delta_M_H(shape, par, k):
    return float(fp.delta_M_H_integral(78, shape, par, k) / fp.delta_M_H_integral(10, shape, par, k))


def main() -> int:
    grid_exp = (2, 4, 6, 8, 10, 13, 16, 20, 26, 32, 39, 52, 65, 78, 104, 156, 260, 520)
    grid_ll = (0.25, 0.5, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 26, 39, 52, 78, 104, 156, 260, 520)
    res = {s: profile(s, g) for s, g in (("exp", grid_exp), ("loglin", grid_ll))}
    passing = [s for s in res if res[s]["passes"]]
    sel = min(passing, key=lambda s: res[s]["sse_min"]) if passing else None
    out = dict(source="Roberts et al. 2026 SportRxiv 910 text p15-16 (model posterior means, local muscle size, shape only); "
                      "Benito 2020 IJERPH 17:1285 Table 2 (+1.11 kg SMM at 10.5 wk, level)",
               rule="prereg R2: |78-week ratio error| <= 25 % and bounded 95 % profile interval; lower SSE if both pass",
               results=res, selected=sel, status="identified (shape and level at the Benito dose)" if sel else "UNIDENTIFIED",
               note="V_B (the Benito dose) stays a symbol: it scales g_M for other doses and is not identified here")
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    for s, r in res.items():
        print(f"{s:7s} par {r['par_hat']:.3f} CI {r['ci95']} k {r['k_M']:.5f} sse {r['sse_min']:.5f} "
              f"78wk model {r['holdout_78']['model']:.3f} obs {r['holdout_78']['obs']:.3f} err {r['holdout_78']['rel_err']:+.3f} pass {r['passes']}")
    print("selected:", sel)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "r1":
        print(json.dumps(r1_diagnostic()["shapes"], indent=1, default=float))
    else:
        sys.exit(main())
