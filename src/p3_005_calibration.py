"""FG-P3-005 (F5): re-fit k_M with the FULL 13-state ODE so that the TOTAL SMM change equals the Benito 2020 target.

Old calibration (system_v3.k_M_from_target): 7 k_M tau_M (1 - exp(-D/tau_M)) = 1.11 kg, i.e. the integral of the
accretion term H was set to the observed TOTAL change. But M' = r_M (L' - H) + H, so the total change also contains
r_M times the non-accretion lean change (energy deficit of the new training, glycogen-independent lean shifts).

Reference condition (Benito et al. 2020 IJERPH 17:1285, Table 2 pooled SMM: +1.11 kg over a mean 10.5 weeks):
  person   sample-size-weighted mean of the Supplementary File 1 study rows: male, 23.2 y, 79.1 kg, 178.5 cm
           (the SMM studies are almost all young men). Body fat 18.6 % (Kim 2017 Korean men, transfer),
           SMM/FFM 0.569 (Looney 2024 InBody 770 means 33.9/59.6, transfer).
  training previously untrained (no habitual structured exercise: PAL_base = PAL_total = 1.55, Kim 2017 men);
           3 sessions/week (Mon/Wed/Fri), 60 working sets/week = V_ref,M 10 per muscle group x 6 groups (g_M = 1),
           20 sets/session x 2.69 min (GymStreak) at Compendium 02054 (3.5 MET) minus 1.0 replaced.
  intake   habitual EI_b (no compensation for the added exercise), carbohydrate share 0.55 (engineering; glycogen only).
Target: M(10.5 weeks) - M(0) = 1.11 kg, solved for k_M by Brent's method for each tau_M.
Identifiability: one target point identifies one combination of (k_M, tau_M) only; the profile over tau_M is reported,
with Abe 2003 (MRI whole-body SMM +4.2 kg at 16 weeks, n = 3) as an out-of-sample comparison, not a fit target.
Output: calibration/p3_005_kM.json (committed; no restricted data).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_005_params as pp  # noqa: E402
import system_v3 as s3  # noqa: E402
from energy_baseline import faucon_ecf  # noqa: E402
from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "p3_005_kM.json")
REF = dict(male=True, age=23.2, bw=79.1, height_cm=178.5, fat_frac=0.186, smm_ffm=0.569, pal=1.55, carb_share=0.55,
           sessions=(0, 2, 4), sets_per_session=20, target_kg=1.11, target_week=10.5)
TAUS = (8.0, 26.0, 52.0)


def reference_model(tau_M: float, k_M: float, ref: dict = REF):
    hp = HallParams()
    bw, F0 = ref["bw"], ref["fat_frac"] * ref["bw"]
    rmr = mifflin_rmr_kcal(ref["male"], bw, ref["height_cm"], ref["age"]) * KCAL
    EI_b = ref["pal"] * rmr
    delta = delta_from_pal(ref["pal"], rmr, bw)
    ECF0 = float(faucon_ecf(ref["male"], bw, ref["height_cm"], ref["age"]))
    base = make_baseline(F0=F0, G0=0.5, ECF0=ECF0, BW0=bw, EI_b=EI_b, CI_b=ref["carb_share"] * EI_b, delta=delta, p=hp)
    M0 = ref["smm_ffm"] * (bw - F0)
    smm = s3.SMMParams(tau_M=tau_M, k_M=k_M)
    m = s3.ModelV3(base=base, strength=s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3), smm=smm, r_M=M0 / base.L0)
    return m, M0, EI_b, delta


def delta_M(tau_M: float, k_M: float, weeks: float = REF["target_week"], ref: dict = REF) -> float:
    m, M0, EI_b, delta = reference_model(tau_M, k_M, ref)
    x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
    window = []
    n_days = int(math.ceil(weeks * 7))
    Ms = [x[s3.I_M]]
    minutes = ref["sets_per_session"] * pp.set_minutes(pp.DEFAULT_REST_S)
    for day in range(n_days):
        train = (day % 7) in ref["sessions"]
        window.append(ref["sets_per_session"] if train else 0)
        window = window[-7:]
        gM = float(s3.dose_smm(sum(window) / 6.0, 10.0))
        bw = float(s3.body_weight(x[0], x[1], x[2], x[3]))
        E_ex = pp.session_energy_kj(pp.MET_CODES["02054"], bw, minutes) if train else 0.0
        u = dict(EI=EI_b, CI=ref["carb_share"] * EI_b, E_ex=E_ex, g=np.zeros(3), gM=gM, delta=delta)
        x, _ = s3.step_day(m, x, u, day)
        Ms.append(x[s3.I_M])
    t = weeks * 7
    lo = int(math.floor(t))
    M_t = Ms[lo] + (Ms[min(lo + 1, n_days)] - Ms[lo]) * (t - lo)
    return float(M_t - Ms[0])


def fit_k(tau_M: float, ref: dict = REF) -> float:
    f = lambda k: delta_M(tau_M, k, ref["target_week"], ref) - ref["target_kg"]
    return brentq(f, 1e-4, 0.2, xtol=1e-9)


def main() -> int:
    out = dict(source="Benito PJ et al. 2020 IJERPH 17:1285, Table 2 pooled whole-body SMM +1.11 kg, mean 10.5 weeks",
               method="full 13-state ODE (system_v3) under the reference condition; Brent root on total dSMM",
               reference=REF, k_M_by_tau={}, legacy_integral_H={}, check={}, abe2003_16wk={}, sensitivity={})
    for tau in TAUS:
        k = fit_k(tau)
        out["k_M_by_tau"][str(int(tau))] = k
        out["legacy_integral_H"][str(int(tau))] = s3.k_M_from_target(tau)
        out["check"][str(int(tau))] = dict(dM_10_5wk=delta_M(tau, k), dM_52wk=delta_M(tau, k, 52.0),
                                           dM_10_5wk_with_legacy_k=delta_M(tau, s3.k_M_from_target(tau)))
        out["abe2003_16wk"][str(int(tau))] = dict(predicted=delta_M(tau, k, 16.0), observed=4.2, note="MRI, n=3, not a fit target")
    # reference-person sensitivity (tau 26): does k_M depend on who the reference is?
    for name, over in dict(female_23y=dict(male=False, bw=60.0, height_cm=163.0, fat_frac=0.30, pal=1.46),
                           male_45y=dict(age=45.0), pal_1_75=dict(pal=1.75), smm_ffm_0_52=dict(smm_ffm=0.52)).items():
        out["sensitivity"][name] = fit_k(26.0, {**REF, **over})
    # identifiability: one target point -> the (log k_M, log tau_M) Jacobian has rank 1
    eps = 1e-3
    k26 = out["k_M_by_tau"]["26"]
    J = np.array([[(delta_M(26.0, k26 * (1 + eps)) - delta_M(26.0, k26 * (1 - eps))) / (2 * eps),
                   (delta_M(26.0 * (1 + eps), k26) - delta_M(26.0 * (1 - eps), k26)) / (2 * eps)]])
    out["identifiability"] = dict(jacobian_dlog=J.tolist(), singular_values=np.linalg.svd(J, compute_uv=False).tolist(),
                                  rank=int(np.linalg.matrix_rank(J)), verdict="UNIDENTIFIED jointly: tau_M stays a scenario (8/26/52); k_M is fitted given tau_M")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("k_M_by_tau", "legacy_integral_H", "check", "abe2003_16wk", "sensitivity", "identifiability")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
