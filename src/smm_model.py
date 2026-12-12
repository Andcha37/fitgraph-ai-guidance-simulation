"""FitGraph research — FG-P2-003-1 Workstream C: whole-body skeletal muscle mass (SMM).

Main path (docs/validation_003_1.md section C):
  BIA ALM --(validated link, KNHANES 2024 co-observed DXA, ages 40-64)--> DXA ALST
  DXA ALST --(MRI-referenced equation from the PRIMARY article, Kim et al. 2002 AJCN 76:378)--> SMM
  + link residual and equation SEE, 0 < SMM <= FFM, SMM_pct = 100 * SMM / W

Nothing here is filled from secondary citations. An equation is usable only when its parameter
record says verified_from_primary_text=True and gives the citation, page/equation label, units,
sex coding and application range. Until then every person gets SMM = null with
missing_reason = "blocked: ..." . FFM or ALM is never substituted for SMM.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SMM_VERSION = "0.1.0"
MAX_DRAWS = 1000

STATUS_TEMPLATE = {
    "equation": {"citation": "Kim J, Wang Z, Heymsfield SB, Baumgartner RN, Gallagher D. Am J Clin Nutr 2002;76(2):378-383. doi:10.1093/ajcn/76.2.378",
                 "verified_from_primary_text": False,
                 "what_is_known_from_abstract": "MRI-referenced total-body SM from DXA ALST; development n=321, validation n=93; BMI < 35; "
                                                "model 1 (ALST) R2=0.96 SEE=1.63 kg; model 2 (ALST+age) and model 3 (ALST+age+sex) SEE=1.58 kg",
                 "missing": ["exact coefficients", "equation labels", "sex coding", "age range", "ALST definition", "MRI SM definition (IMAT-free or not)"],
                 "blocked_reason": "full text requires subscription; researcher library access requested"},
    "link_bia_to_dxa": {"verified": False,
                        "blocked_reason": "KNHANES 2024 DXA file (separate DB, age 40+) not obtained; researcher download needed"},
}


def blocked_reason(sp: dict | None) -> str | None:
    if not sp:
        return "blocked: no SMM parameter record"
    eq, ln = sp.get("equation", {}), sp.get("link_bia_to_dxa", {})
    if not eq.get("verified_from_primary_text"):
        return "blocked: primary-text SMM equation not verified"
    need = {"coef", "see_kg", "units", "sex_coding", "age_range", "bmi_max", "equation_label"}
    if not need <= set(eq):
        return f"blocked: equation record incomplete ({sorted(need - set(eq))})"
    if not ln.get("verified"):
        return "blocked: BIA ALM -> DXA ALST link not validated"
    return None


def smm_from_alst(eq: dict, alst_kg: np.ndarray, age: np.ndarray, sex: np.ndarray) -> np.ndarray:
    """Linear MRI-referenced equation with the article's own coefficient names: const, alst, age, sex.
    sex is recoded with the article's coding given in eq['sex_coding'] (e.g. {"1": 1, "2": 0})."""
    c = eq["coef"]
    sx = np.array([eq["sex_coding"][str(int(s))] for s in sex], float) if "sex" in c else 0.0
    return c.get("const", 0.0) + c["alst"] * alst_kg + c.get("age", 0.0) * age + c.get("sex", 0.0) * sx


def add_smm(pop: pd.DataFrame, sp: dict | None, seed) -> tuple[pd.DataFrame, dict]:
    out = pop.copy()
    reason = blocked_reason(sp)
    if reason:
        out["SMM_kg"] = np.nan
        out["SMM_pct"] = np.nan
        out["smm_missing_reason"] = reason
        return out, {"status": "BLOCKED", "reason": reason, "n": len(out)}
    eq, ln = sp["equation"], sp["link_bia_to_dxa"]
    rng = np.random.default_rng(seed)
    n = len(out)
    lo_age, hi_age = ln["age_range"]
    in_range = out.age.between(lo_age, hi_age).to_numpy() & out.age.between(*eq["age_range"]).to_numpy()
    bmi = (out.HE_wt / (out.HE_ht / 100) ** 2).to_numpy()
    in_range &= bmi < eq["bmi_max"]
    smm = np.full(n, np.nan)
    redraws = 0
    idx = np.where(in_range)[0]
    pending = idx.copy()
    tries = np.zeros(n, int)
    while len(pending):
        tries[pending] += 1
        if tries[pending].max() > MAX_DRAWS:
            raise RuntimeError("SMM rejection cap reached")
        sexv = out.sex.to_numpy()[pending]
        alm = out.ALM.to_numpy()[pending]
        alst = np.array([ln["coef"][str(int(s))]["const"] + ln["coef"][str(int(s))]["alm"] * x for s, x in zip(sexv, alm)])
        alst = alst + rng.normal(0, ln["resid_sd"], len(pending))
        v = smm_from_alst(eq, alst, out.age.to_numpy()[pending], sexv) + rng.normal(0, eq["see_kg"], len(pending))
        ok = (v > 0) & (v <= out.FFM.to_numpy()[pending])
        smm[pending[ok]] = v[ok]
        redraws += int((~ok).sum())
        pending = pending[~ok]
    out["SMM_kg"] = np.round(smm, 2)
    out["SMM_pct"] = np.round(100 * smm / out.HE_wt.to_numpy(), 2)
    out["smm_missing_reason"] = np.where(in_range, None, "outside validated age/BMI range")
    return out, {"status": "GENERATED", "redraws": redraws, "share_in_range": float(in_range.mean()),
                 "error_model": "link residual and equation SEE assumed independent (conservative alternative not yet run)"}


def fit_bia_dxa_link(df: pd.DataFrame, w: str = "wt", psu: str = "psu", k: int = 5, seed: int = 0) -> dict:
    """Weighted linear DXA ALST ~ BIA ALM per sex, with PSU-grouped k-fold cross-validation.
    df columns: sex, ALM (BIA), ALST (DXA, lean soft tissue without bone), wt, psu. Aggregate output only."""
    out = {}
    rng = np.random.default_rng(seed)
    for s in (1, 2):
        d = df[df.sex == s]
        X = np.column_stack([np.ones(len(d)), d.ALM.to_numpy(float)])
        y, ww = d.ALST.to_numpy(float), d[w].to_numpy(float)
        beta = np.linalg.solve((X.T * ww) @ X, (X.T * ww) @ y)
        res = y - X @ beta
        psus = d[psu].unique()
        fold = dict(zip(psus, rng.permutation(len(psus)) % k))
        f = d[psu].map(fold).to_numpy()
        pred = np.empty(len(d))
        for i in range(k):
            tr, te = f != i, f == i
            bt = np.linalg.solve((X[tr].T * ww[tr]) @ X[tr], (X[tr].T * ww[tr]) @ y[tr])
            pred[te] = X[te] @ bt
        diff = pred - y
        out[str(s)] = {"n": int(len(d)), "const": float(beta[0]), "alm": float(beta[1]),
                       "resid_sd": float(np.sqrt(np.average(res ** 2, weights=ww))),
                       "cv_rmse": float(np.sqrt(np.average(diff ** 2, weights=ww))), "cv_bias": float(np.average(diff, weights=ww)),
                       "bland_altman_loa": [float(np.average(diff, weights=ww) - 1.96 * np.sqrt(np.average((diff - np.average(diff, weights=ww)) ** 2, weights=ww))),
                                            float(np.average(diff, weights=ww) + 1.96 * np.sqrt(np.average((diff - np.average(diff, weights=ww)) ** 2, weights=ww)))]}
    return out


def status_report() -> dict:
    return {"version": SMM_VERSION, "status": "BLOCKED", **STATUS_TEMPLATE,
            "checks": {"S0": "BLOCKED", "S1": "BLOCKED", "S2": "PASS (synthetic unit tests of the equation machinery)",
                       "S3": "NOT_EVALUATED (no SMM generated)", "S4": "BLOCKED"}}


if __name__ == "__main__":
    p = Path("results/v003_1/smm_validation.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(status_report(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {p}")


# ====================================================================== FG-P2-003-2: provisional SMM
SMM_PROV_VERSION = "0.2.0"
EQUATIONS = {
    # Kim et al. 2002 AJCN 76:378 Table 2, as transcribed by the researcher (ChatGPT review); the primary text
    # could not be opened by Claude (HTTP 403), so the transcription is not independently verified.
    "KIM2002_M1": {"coef": {"const": -1.01, "alst": 1.19}, "see_kg": 1.63, "input": "DXA ALST (kg)",
                   "status": "researcher_provided_not_verified_by_claude"},
    "KIM2002_M2": {"coef": {"const": 0.35, "alst": 1.17, "age": -0.02}, "see_kg": 1.58, "input": "DXA ALST (kg)",
                   "status": "researcher_provided_not_verified_by_claude"},
    "KIM2002_M3": {"coef": {"const": 0.97, "alst": 1.13, "age": -0.02, "sex": 0.61}, "see_kg": 1.58, "input": "DXA ALST (kg)",
                   "sex_coding": {"1": 1, "2": 0}, "bmi_max": 35.0, "status": "researcher_provided_not_verified_by_claude"},
    # McCarthy et al. 2023 Sci Rep 13:2590 Table 3 final model (n=475, Caucasian, Hologic); RMSE 1.74 belongs to the
    # development model and is NOT an SEE. Verified from the open text. Comparison of means only.
    "MCCARTHY2023": {"coef": {"const": -0.63, "alst": 1.12}, "see_kg": None, "input": "DXA ALM (kg)", "status": "verified_open_text"},
    # Kim 2004 (IMAT-free SM) as tabulated in McCarthy 2023 Table 4. Comparison of means only.
    "KIM2004_AGE": {"coef": {"const": -0.14, "alst": 1.18, "age": -0.03}, "see_kg": None, "input": "DXA ALM (kg)",
                    "status": "secondary_table_McCarthy2023"},
}
# KNHANES 2024 (Yoo et al. 2026 JKMS 41:e256): mean ASM InBody 970 vs Lunar Prodigy, text values.
LINK_D = {(50, 54): 23.77 - 23.10, (55, 59): 23.41 - 22.64}
LINK_D_POOLED = sum(LINK_D.values()) / len(LINK_D)
SMM_SCENARIOS = ("P0", "P1", "P1_EXT")


def eq_predict(name: str, x_kg, age, sex) -> np.ndarray:
    e = EQUATIONS[name]
    x = np.asarray(x_kg, float)
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("ALST/ALM must be finite and non-negative (kg)")
    c = e["coef"]
    out = c["const"] + c["alst"] * x + c.get("age", 0.0) * np.asarray(age, float)
    if "sex" in c:
        s = np.asarray(sex)
        if not np.isin(s, [1, 2]).all():
            raise ValueError("sex must be 1 (male) or 2 (female)")
        out = out + c["sex"] * np.where(s == 1, 1.0, 0.0)
    return out


def link_alst(alm, age, scenario: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (ALST input, link applied flag, link extrapolated flag)."""
    alm, age = np.asarray(alm, float), np.asarray(age, float)
    if scenario == "P0":
        return alm.copy(), np.zeros(len(alm), bool), np.zeros(len(alm), bool)
    d = np.zeros(len(alm))
    inband = np.zeros(len(alm), bool)
    for (lo, hi), v in LINK_D.items():
        m = (age >= lo) & (age <= hi)
        d[m], inband[m] = v, True
    if scenario == "P1":
        return alm - d, inband, np.zeros(len(alm), bool)
    if scenario == "P1_EXT":
        return alm - LINK_D_POOLED, np.ones(len(alm), bool), ~inband
    raise ValueError(scenario)


def add_smm_provisional(pop: pd.DataFrame, scenario: str, seed, equation: str = "KIM2002_M3",
                        max_draws: int = MAX_DRAWS) -> tuple[pd.DataFrame, dict]:
    """Provisional whole-body SMM. Verified columns (SMM_kg, SMM_pct) are NOT touched."""
    out = pop.copy()
    if scenario == "none":
        out["SMM_est_provisional_kg"] = np.nan
        out["SMM_pct_provisional"] = np.nan
        out["smm_scenario"] = "none"
        return out, {"status": "NOT_GENERATED"}
    eq = EQUATIONS[equation]
    rng = np.random.default_rng(seed)
    n = len(out)
    alst, applied, extrap = link_alst(out.ALM.to_numpy(float), out.age.to_numpy(float), scenario)
    if np.any(alst <= 0):
        raise ValueError("link produced non-positive ALST")
    mean = eq_predict(equation, alst, out.age.to_numpy(float), out.sex.to_numpy())
    ffm = out.FFM.to_numpy(float)
    smm = np.full(n, np.nan)
    pending = np.arange(n)
    tries = np.zeros(n, int)
    redraws = 0
    causes = {"le_zero": 0, "gt_ffm": 0}
    sd = eq["see_kg"] or 0.0
    while len(pending):
        tries[pending] += 1
        if tries[pending].max() > max_draws:
            raise RuntimeError(f"SMM redraw cap {max_draws} reached for {int((tries > max_draws).sum())} people")
        v = mean[pending] + rng.normal(0, sd, len(pending))
        ok = (v > 0) & (v <= ffm[pending])
        causes["le_zero"] += int((v <= 0).sum())
        causes["gt_ffm"] += int((v > ffm[pending]).sum())
        smm[pending[ok]] = v[ok]
        redraws += int((~ok).sum())
        pending = pending[~ok]
    w = out.HE_wt.to_numpy(float)
    bmi = w / (out.HE_ht.to_numpy(float) / 100) ** 2
    out["SMM_est_provisional_kg"] = np.round(smm, 2)
    out["SMM_pct_provisional"] = np.round(100 * smm / w, 2)
    out["smm_scenario"] = scenario
    out["smm_equation"] = equation
    out["smm_source"] = "Kim2002 Table 2 (researcher-provided transcription)" if equation.startswith("KIM2002") else equation
    out["smm_link"] = {"P0": "identity_assumption", "P1": "KNHANES2024_InBody970_minus_LunarProdigy_mean_by_age_50_59",
                       "P1_EXT": "pooled_mean_offset_0.72kg_all_ages"}[scenario]
    out["smm_validation"] = "UNVALIDATED_TRANSFER"
    out["smm_link_applied"] = applied
    out["smm_link_extrapolated"] = extrap
    out["smm_bmi_out_of_range"] = bmi >= eq.get("bmi_max", 35.0)
    meta = {"status": "PROVISIONAL", "version": SMM_PROV_VERSION, "scenario": scenario, "equation": equation,
            "equation_status": eq["status"], "residual": f"N(0, {sd}^2) borrowed from the article SEE (assumption)",
            "redraws": redraws, "redraw_rate_per_person": redraws / n if n else float("nan"), "redraw_causes": causes,
            "link_sigma": "UNDETERMINED (no SD / limits of agreement reported)",
            "bmi_out_of_range": int(out.smm_bmi_out_of_range.sum()), "link_extrapolated": int(extrap.sum()),
            "note": "Provisional estimate; not an MRI-validated value; no Korean representativeness claim."}
    return out, meta
