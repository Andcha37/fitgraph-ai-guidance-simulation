"""Initial ECF, habitual activity (PAL_base) and initial energy balance (FG-P3-002 §4).

ECF0: Faucon et al. 2022, Kidney Int Rep 7:810-822 (PMC9039904), "model 6"
(final coefficients from the pooled development + internal validation sets; read from the article PDF):
    ECF [L] = a + 0.1393 * weight [kg] + 0.0455 * height [cm] + 0.0125 * age [years]
    a = -2.6631 (male), -3.3407 (female)
Reference method 51Cr-EDTA distribution volume; healthy French adults referred before live kidney donation
(Bichat n=228, external validation Tenon n=142; mean age about 45-48 y, BMI about 26).
External validation: median bias -0.20 L (95% CI -0.35 to -0.05), IQR of bias 0.88 L, P10 90.9 %.
Licence CC BY-NC-ND 4.0 (equation cited, not redistributed text).
Transfer to the Korean generated population is an assumption (L3): different body build, age range 19-64,
no Korean validation. Uncertainty is carried as an additive error with scale from the IQR of the bias
(IQR 0.88 L -> SD about 0.88/1.349 = 0.65 L under normality; an approximation, flagged).

Energy:
  * PAL_base is habitual activity WITHOUT structured exercise; it sets delta through Hall eq (8).
  * Structured exercise energy E_ex is an input of the coupled system, counted only above the habitual level
    (net MET). Exercise frequency is never converted into PAL.
  * Two initial-energy scenarios, kept apart:
      'balance'   EI_b = PAL_base * RMR (Mifflin), so dx = 0 at t = 0.
      'imbalance' EI_b as in 'balance' for K; actual intake EI(t) = EI_b + dEI_scenario (explicit scenario).
    The single-day 24-h recall (N1_emp joint distribution) is used for macronutrient *shares* only, never as the
    person's long-term intake level.
"""
from __future__ import annotations

import numpy as np

from physiology_hall import KCAL, HallParams, make_baseline, mifflin_rmr_kcal, delta_from_pal

FAUCON_M6 = dict(alpha_male=-2.6631, alpha_female=-3.3407, weight=0.1393, height=0.0455, age=0.0125,
                 bias_iqr_L=0.88, source="Faucon 2022 KIR model 6 (read from article PDF)")


def faucon_ecf(sex_male, weight_kg, height_cm, age_y):
    a = np.where(np.asarray(sex_male, bool), FAUCON_M6["alpha_male"], FAUCON_M6["alpha_female"])
    return a + FAUCON_M6["weight"] * np.asarray(weight_kg, float) + FAUCON_M6["height"] * np.asarray(height_cm, float) \
        + FAUCON_M6["age"] * np.asarray(age_y, float)


def faucon_ecf_draw(sex_male, weight_kg, height_cm, age_y, rng: np.random.Generator, scale: float = 1.0):
    """ECF0 with transfer/estimation error, SD = scale * IQR/1.349 (scale = sensitivity factor, L3)."""
    mu = faucon_ecf(sex_male, weight_kg, height_cm, age_y)
    return mu + rng.normal(0.0, scale * FAUCON_M6["bias_iqr_L"] / 1.349, size=np.shape(mu))


# Compendium-style MET values are NOT re-checked from the source in this task (L3 scenario values).
RT_NET_MET_SCENARIO = dict(low=2.5, mid=3.5, high=5.0)   # MET above the ~1-1.5 MET habitual level, L3


def exercise_energy_kj(net_met: float, bw_kg: float, minutes: float) -> float:
    """Net session energy (1 MET = 1 kcal/kg/h), counted only above habitual activity."""
    return net_met * bw_kg * minutes / 60.0 * KCAL


def initial_baseline(sex_male: bool, weight_kg: float, height_cm: float, age_y: float, F0: float,
                     pal_base: float, carb_share: float, G0: float = 0.5, ECF0: float | None = None,
                     p: HallParams = HallParams()):
    """Baseline in energy balance at t = 0 ('balance' scenario).

    carb_share: carbohydrate share of energy from the single-day nutrition model (composition only).
    """
    if not 0 < carb_share < 1:
        raise ValueError("carb_share in (0, 1)")
    if not 1.0 < pal_base < 2.5:
        raise ValueError("PAL_base outside (1.0, 2.5)")
    rmr_kj = mifflin_rmr_kcal(sex_male, weight_kg, height_cm, age_y) * KCAL
    EI_b = pal_base * rmr_kj
    delta = delta_from_pal(pal_base, rmr_kj, weight_kg, p)
    ecf = float(faucon_ecf(sex_male, weight_kg, height_cm, age_y)) if ECF0 is None else ECF0
    b = make_baseline(F0=F0, G0=G0, ECF0=ecf, BW0=weight_kg, EI_b=EI_b, CI_b=carb_share * EI_b, delta=delta, p=p)
    return b, dict(rmr_kj=rmr_kj, EI_b=EI_b, delta=delta, ECF0=ecf)


def intake_schedule(b, scenario: str = "balance", dEI: float = 0.0, carb_share: float | None = None):
    """Returns inputs(day) for the Hall block. 'imbalance' adds a constant dEI (kJ/d) from day 0."""
    if scenario not in ("balance", "imbalance"):
        raise ValueError(scenario)
    share = b.CI_b / b.EI_b if carb_share is None else carb_share
    EI = b.EI_b + (dEI if scenario == "imbalance" else 0.0)
    return lambda day: dict(EI=EI, CI=share * EI)
