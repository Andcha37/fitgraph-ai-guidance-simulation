"""FG-P3-006: full-ODE calibration and out-of-sample checks of the effect paths (docs/validation_p3_006_prereg.md 3a).

  C6-E6   alpha_P per tau_M: Morton 2018 (protein 1.4 -> 1.8 g/kg/d, 13 weeks RET) Delta FFM +0.30 kg over control.
          Reference person and training = the k_M reference (p3_005_calibration.REF). Isoenergetic design (the engine's own
          protein rule: extra protein displaces carbohydrate and fat in the usual ratio), so glycogen/ECF effects of the
          lower carbohydrate are inside the contrast and alpha_P only takes the remainder. The energy-added design is
          reported (it gives alpha_P < 0: the Hall partition alone exceeds +0.30 kg).
          Out of sample: Tagawa 2021 above 1.3 g/kg: +0.12 (0.11, 0.14) kg LBM per +0.1 g/kg; Morton 1RM +2.49 kg via E8.
  C6-E4b  xi_s: Nedeltcheva 2010 (PMC2951287), 14 days at 1450 kcal/d (48/34/18 % C/F/P), TST 7.42 h (8.5 h TIB) vs
          5.23 h (5.5 h TIB); adjusted contrasts (5.5 - 8.5 h) dFM +0.7 (SE 0.35), dFFM -1.0 (0.28), dW -0.2 (0.23) kg.
          Person: 41 y, 81.25 kg, 25.7 kg fat (DXA), 172.5 cm (BMI 27.3), male (7 of 10), measured RMR 1624 kcal,
          pre-study balance at the DLW TEE 2137 kcal/d. FFM = W - F (scale weight minus DXA fat, as in the paper).
  C6-E4a  Tasali 2022: habitual 6.0 h, +1.2 h for 14 days -> dEI; predicted dW vs the observed -0.87 (-1.39, -0.35) kg
          (weight was not used in the fit: out of sample).
Output: calibration/p3_006_paths.json (committed; published numbers and model outputs only).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_005_calibration as c5  # noqa: E402
import p3_005_params as pp  # noqa: E402
import p3_006_paths as px  # noqa: E402
import system_v3 as s3  # noqa: E402
from energy_baseline import faucon_ecf  # noqa: E402
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal, body_weight, jackson_fat_kg  # noqa: E402

OUT = px.CAL_FILE
KM = json.load(open(os.path.join(c5.ROOT, "calibration", "p3_005_kM.json")))["k_M_by_tau"]


# ------------------------------------------------------------------ E6 (Morton)
def morton_run(tau: float, alpha: float, P: float, weeks: float = 13.0, a8: float = 0.0, energy: str = "isoenergetic"):
    ref = c5.REF
    m, M0, EI_b, delta = c5.reference_model(tau, float(KM[str(int(tau))]))
    x = m.x0(np.array([80.0, 100.0, 120.0]), M0)
    if a8:
        minutes0 = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
        E_ref = 3 * pp.session_energy_kj(pp.MET_CODES["02054"], ref["bw"], minutes0) / 7.0
        TMg, Mg = s3.reference_M_path(m, x, dict(EI=EI_b, CI=ref["carb_share"] * EI_b, E_ex=E_ref, delta=delta))
        m.strength = s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3, a=a8, b_N=[0.05] * 3, M_ref_T=TMg, M_ref=Mg)
    x0 = x.copy()
    extra_kcal = (P - px.P_REF) * ref["bw"] * 4.0
    fP = px.f_protein(P, alpha)
    window = []
    minutes = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
    for day in range(int(round(weeks * 7))):
        train = (day % 7) in ref["sessions"]
        window = (window + [ref["sets_per_session"] if train else 0])[-7:]
        gM = float(s3.dose_smm(sum(window) / 6.0, 10.0))
        g = np.ones(3) if any(window) else np.zeros(3)          # reference prescription: g = 1 while training
        bw = float(body_weight(x[0], x[1], x[2], x[3]))
        E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
        if energy == "isoenergetic":
            # the engine's protein rule: extra protein displaces carbohydrate and fat in the usual ratio (0.55 : 0.30)
            EI, CI = EI_b, ref["carb_share"] * EI_b - extra_kcal * KCAL * 0.55 / 0.85
        else:
            EI, CI = EI_b + extra_kcal * KCAL, ref["carb_share"] * EI_b
        u = dict(EI=EI, CI=CI, E_ex=E_ex, g=g, gM=gM, delta=delta, fH=fP)
        x, _ = s3.step_day(m, x, u, day)
    W = lambda z: float(body_weight(z[0], z[1], z[2], z[3]))
    return dict(dFFM=(W(x) - x[0]) - (W(x0) - x0[0]), dL=x[1] - x0[1], dM=x[s3.I_M] - x0[s3.I_M], dS=(x[s3.I_S] - x0[s3.I_S]).tolist(), dW=W(x) - W(x0))


def fit_alpha(tau: float) -> dict:
    ctl = morton_run(tau, 0.0, px.P_REF)
    target = 0.30

    def f(a):
        return morton_run(tau, a, 1.8)["dFFM"] - ctl["dFFM"] - target
    energy_only = morton_run(tau, 0.0, 1.8)["dFFM"] - ctl["dFFM"]
    energy_added_only = morton_run(tau, 0.0, 1.8, energy="added")["dFFM"] - morton_run(tau, 0.0, px.P_REF, energy="added")["dFFM"]
    a = brentq(f, 0.0, 4.0, xtol=1e-7)
    # out of sample: Tagawa above 1.3 g/kg, +0.1 g/kg (1.4 -> 1.5) at 13 weeks
    tag = morton_run(tau, a, 1.5)["dFFM"] - ctl["dFFM"]
    # Morton 1RM via E8 (a = 2/3), bench, 13 weeks
    c8 = morton_run(tau, 0.0, px.P_REF, a8=2 / 3)
    p8 = morton_run(tau, a, 1.8, a8=2 / 3)
    return dict(alpha_P=a, isoenergetic_carb_shift_only_dFFM=energy_only, energy_added_only_dFFM=energy_added_only,
                note_energy_added="if the supplement ADDS 0.4 g/kg x 4 kcal, the Hall partition alone gives more FFM than Morton's"
                                  " +0.30 kg -> alpha_P < 0 (not identifiable under that design assumption); isoenergetic is the reference", tagawa_dFFM_per_0p1=tag, tagawa_obs=(0.12, 0.11, 0.14),
                morton_1RM_E8_kg=[p - c for p, c in zip(p8["dS"], c8["dS"])], morton_1RM_obs=(2.49, 0.64, 4.33),
                dSMM_protein_minus_control=p8["dM"] - c8["dM"])


# ------------------------------------------------------------------ E4b (Nedeltcheva)
NED = dict(age=41.0, bw=81.25, fat=25.7, height_cm=172.5, male=True, rmr_kcal=1624.0, tee_kcal=2137.0, ei_kcal=1450.0, carb=0.48,
           tst_ctl=7.42, tst_sr=5.23, days=14)
NED_OBS = dict(dFM=(0.7, 0.35), dFFM=(-1.0, 0.28), dW=(-0.2, 0.23))
NED_ARM_8_5 = dict(dW=-2.9, dFM=-1.4, dFFM=-1.5)


def ned_model():
    hp = HallParams()
    rmr = NED["rmr_kcal"] * KCAL
    pal = NED["tee_kcal"] / NED["rmr_kcal"]
    EI_b = NED["tee_kcal"] * KCAL
    ECF0 = float(faucon_ecf(NED["male"], NED["bw"], NED["height_cm"], NED["age"]))
    base = make_baseline(F0=NED["fat"], G0=0.5, ECF0=ECF0, BW0=NED["bw"], EI_b=EI_b, CI_b=NED["carb"] * EI_b,
                         delta=delta_from_pal(pal, rmr, NED["bw"]), p=hp)
    M0 = 0.55 * (NED["bw"] - NED["fat"])
    m = s3.ModelV3(base=base, strength=s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3), smm=None, r_M=M0 / base.L0)
    return m, M0


def ned_arm(xi: float, tst: float) -> dict:
    m, M0 = ned_model()
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    x0 = x.copy()
    nights = [NED["tst_ctl"]] * 7
    max_res = 0.0
    for day in range(NED["days"]):
        z = px.z_sleep(float(np.mean(nights)), NED["tst_ctl"])
        u = dict(EI=NED["ei_kcal"] * KCAL, CI=NED["carb"] * NED["ei_kcal"] * KCAL, g=np.zeros(3), gM=0.0, delta=m.base.delta)
        if xi and z > 0:
            u["xi_p"] = xi * z
        x, dg = s3.step_day(m, x, u, day)
        max_res = max(max_res, abs(dg["energy_residual"]))
        nights = (nights + [tst])[-7:]
    W = lambda z: float(body_weight(z[0], z[1], z[2], z[3]))
    return dict(dW=W(x) - W(x0), dFM=x[0] - x0[0], dFFM=(W(x) - x[0]) - (W(x0) - x0[0]), max_energy_residual=max_res)


def ned_contrast(xi: float) -> dict:
    a, b = ned_arm(0.0, NED["tst_ctl"]), ned_arm(xi, NED["tst_sr"])
    return {k: b[k] - a[k] for k in ("dW", "dFM", "dFFM")}, a, b


def fit_xi() -> dict:
    def sse(xi):
        c, _, _ = ned_contrast(xi)
        return sum(((c[k] - m) / se) ** 2 for k, (m, se) in NED_OBS.items())
    r = minimize_scalar(sse, bounds=(0.0, 3.0), method="bounded", options=dict(xatol=1e-5))
    xi = float(r.x)
    c, a, b = ned_contrast(xi)
    eps = 1e-3
    cp, _, _ = ned_contrast(xi + eps)
    cm, _, _ = ned_contrast(max(0.0, xi - eps))
    J = [(cp[k] - cm[k]) / (xi + eps - max(0.0, xi - eps)) for k in ("dFM", "dFFM", "dW")]
    return dict(xi_s=xi, sse=float(r.fun), contrast_fit=c, contrast_obs={k: v[0] for k, v in NED_OBS.items()},
                arm_8_5_model=a, arm_8_5_obs=NED_ARM_8_5, arm_5_5_model=b, jacobian_dFM_dFFM_dW=J,
                note="one parameter, three contrasts; energy conservation ties dFM and dFFM (Hall energy densities)")


# ------------------------------------------------------------------ E4a (Tasali, out of sample)
def tasali_check(sex: str = "M") -> dict:
    hp = HallParams()
    male = sex == "M"
    bw, h = (85.0, 175.0) if male else (72.0, 162.0)
    age = 30.0
    rmr = mifflin_rmr_kcal(male, bw, h, age) * KCAL
    pal = pp.PAL_HAN2023[(sex, "20-39")][0]
    EI_b = pal * rmr
    F0 = jackson_fat_kg(male, bw, h / 100.0, age)
    ECF0 = float(faucon_ecf(male, bw, h, age))
    base = make_baseline(F0=F0, G0=0.5, ECF0=ECF0, BW0=bw, EI_b=EI_b, CI_b=0.5 * EI_b, delta=delta_from_pal(pal, rmr, bw), p=hp)
    M0 = 0.55 * (bw - F0)
    m = s3.ModelV3(base=base, strength=s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3), smm=None, r_M=M0 / base.L0)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    W0 = float(body_weight(x[0], x[1], x[2], x[3]))
    mu, sd7 = 6.0, pp.SLEEP_SD_H / math.sqrt(7.0)
    nights = [mu] * 7
    dEIs = []
    for day in range(14):
        dEI = px.dEI_sleep_kcal(float(np.mean(nights)), mu, sd7, "tasali_sym")
        dEIs.append(dEI)
        EI = EI_b + dEI * KCAL
        u = dict(EI=EI, CI=0.5 * EI, g=np.zeros(3), gM=0.0, delta=base.delta)
        x, _ = s3.step_day(m, x, u, day)
        nights = (nights + [mu + 1.2])[-7:]
    return dict(sex=sex, dEI_day14_kcal=dEIs[-1], dEI_mean_kcal=float(np.mean(dEIs)),
                dW_model=float(body_weight(x[0], x[1], x[2], x[3])) - W0, dW_obs=(-0.87, -1.39, -0.35))


def main() -> int:
    out = dict(version="FG-P3-006 2026-12-08", alpha_P_by_tau={}, morton={}, sources=dict(
        E6="Morton 2018 BJSM PMC5867436; Tagawa 2021 (out of sample)", E4b="Nedeltcheva 2010 PMC2951287 Table 1",
        E4a="Tasali 2022 PMC8822469 (individual-change slope -162.3 kcal/d/h; weight change out of sample)"))
    for tau in (8.0, 26.0, 52.0):
        r = fit_alpha(tau)
        out["alpha_P_by_tau"][str(int(tau))] = r["alpha_P"]
        out["morton"][str(int(tau))] = r
        print("tau", tau, json.dumps(r, default=float))
    out["nedeltcheva"] = fit_xi()
    out["xi_s"] = out["nedeltcheva"]["xi_s"]
    print(json.dumps(out["nedeltcheva"], indent=1, default=float))
    out["tasali"] = [tasali_check("M"), tasali_check("F")]
    print(json.dumps(out["tasali"], indent=1, default=float))
    json.dump(out, open(OUT, "w"), indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
