"""FitGraph research — FG-P2-003-2: provisional SMM and body-score strength sensitivity
(docs/validation_003_2.md sections C and A+). Outputs are local only (results/v003_2/).

Inputs: results/knhanes_model_params.json (aggregate KNHANES parameters) and
results/v003_1/strength_params_v2.json (public-data strength fit).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_population_v2 as g2  # noqa: E402
import population_generator as pg  # noqa: E402
import smm_model as smm  # noqa: E402
import strength_model_v2 as s2  # noqa: E402
import strength_report_v2 as sr  # noqa: E402

DEV, FINAL = 20261129, [20261130, 20261131, 20261132, 20261133, 20261134]
BANDS = [(18, 29), (30, 39), (40, 49), (50, 59), (60, 64)]
RHOS = (0.0, 0.2, 0.4)
Q = [0.05, 0.25, 0.5, 0.75, 0.95]


def qd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std()), **{f"p{int(q * 100):02d}": float(np.quantile(v, q)) for q in Q}}


def smm_block(pop: pd.DataFrame, seed: int) -> tuple[dict, dict]:
    out, gens = {}, {}
    for sc in smm.SMM_SCENARIOS:
        g, meta = smm.add_smm_provisional(pop, sc, seed)
        gens[sc] = g
        ok = (g.SMM_est_provisional_kg > 0) & (g.SMM_est_provisional_kg <= g.FFM + 0.005)
        pct_ok = (np.abs(g.SMM_pct_provisional - 100 * g.SMM_est_provisional_kg / g.HE_wt) <= 0.02)
        r = {"meta": meta, "S3_pass": bool(ok.all()), "S3b_pass": bool(pct_ok.all() and (np.abs(g.FM + g.FFM - g.HE_wt) <= 0.02).all()),
             "verified_columns_untouched": bool(("SMM_kg" not in g) or g.SMM_kg.isna().all()),
             "by_sex_age": {}}
        for s in (1, 2):
            for lo, hi in BANDS:
                m = (g.sex == s) & g.age.between(lo, hi)
                r["by_sex_age"][f"{s}|{lo}-{hi}"] = {"SMM_kg": qd(g.loc[m, "SMM_est_provisional_kg"]), "SMM_pct": qd(g.loc[m, "SMM_pct_provisional"]),
                                                     "SMM_over_FFM_mean": float((g.loc[m, "SMM_est_provisional_kg"] / g.loc[m, "FFM"]).mean())}
            m = g.sex == s
            r[f"sex{s}"] = {"SMM_kg": qd(g.loc[m, "SMM_est_provisional_kg"]), "SMM_pct": qd(g.loc[m, "SMM_pct_provisional"]),
                            "ALM_kg": qd(g.loc[m, "ALM"]), "FFM_kg": qd(g.loc[m, "FFM"])}
        exp_bmi = int((g.HE_wt / (g.HE_ht / 100) ** 2 >= 35).sum())
        exp_ext = int((~g.age.between(50, 59)).sum()) if sc == "P1_EXT" else 0
        r["S_cov_pass"] = meta["bmi_out_of_range"] == exp_bmi and meta["link_extrapolated"] == exp_ext
        out[sc] = r
    # S-cmp: mean-equation spread with the P0 input (ALST := ALM) and P0 - P1
    cmp_ = {}
    a, age, sex = pop.ALM.to_numpy(float), pop.age.to_numpy(float), pop.sex.to_numpy()
    base = smm.eq_predict("KIM2002_M3", a, age, sex)
    for e in ("KIM2002_M1", "KIM2002_M2", "MCCARTHY2023", "KIM2004_AGE"):
        d = smm.eq_predict(e, a, age, sex) - base
        cmp_[f"{e}_minus_M3"] = {"overall": float(d.mean()),
                                 **{f"{s}|{lo}-{hi}": float(d[(sex == s) & (age >= lo) & (age <= hi)].mean()) for s in (1, 2) for lo, hi in BANDS}}
    for sc in ("P1", "P1_EXT"):
        alst, _, _ = smm.link_alst(a, age, sc)
        d = smm.eq_predict("KIM2002_M3", alst, age, sex) - base
        cmp_[f"{sc}_minus_P0_mean"] = {"overall": float(d.mean()),
                                       **{f"{s}|{lo}-{hi}": float(d[(sex == s) & (age >= lo) & (age <= hi)].mean()) for s in (1, 2) for lo, hi in BANDS}}
    out["S_cmp_mean_differences_kg"] = cmp_
    return out, gens


def body_score(pop: pd.DataFrame, params: dict, pbf_source: str = "primary_2022_wt_bia") -> np.ndarray:
    return g2.body_score(pop, params, pbf_source)


def body_block(pop: pd.DataFrame, sp2: dict, params: dict, seed: int) -> dict:
    A = body_score(pop, params)
    out = {"A_check": {"mean": float(A.mean()), "sd": float(A.std()), "skew": float(((A - A.mean()) ** 3).mean() / A.std() ** 3),
                       "share_abs_gt2": float((np.abs(A) > 2).mean()), "expected_share_abs_gt2_normal": 0.0455,
                       "definition": "A = -(PBF - PBF_hat(age, H, W)) / resid_sd: FFM residual given sex, age, height, weight"},
           "B1": {}, "runs": {}}
    gens = {}
    for rho in RHOS:
        psd = {}
        for s in (1, 2):
            try:
                s2.body_corr_factor(s2.corr_lambda(sp2, s, 0.75), rho)
                psd[str(s)] = True
            except ValueError:
                psd[str(s)] = False
        out["B1"][f"rho={rho}"] = psd
        if not all(psd.values()):
            out["runs"][f"rho={rho}"] = {"status": "NOT_EVALUATED (PSD violated)"}
            continue
        g, meta = s2.add_strength_v2(pop, sp2, seed, "Q_T1", 0.75, "AGE_NEAREST", rho=rho, body_score=A)
        gens[rho] = g
        r = {"G2": meta["rejection_rate_per_person"], "G2_pass": meta["rejection_rate_per_person"] <= 0.005,
             "G1_pass": bool((g[[f"latent_e1rm_{l}_kg" for l in s2.LIFTS]] > 0).all().all())}
        corrA = {}
        for s in (1, 2):
            m = (g.sex == s).to_numpy()
            for l in s2.LIFTS:
                # residual of log e1RM on log BW and age (within sex) to remove the bodyweight effect
                y = np.log(g.loc[m, f"latent_e1rm_{l}_kg"].to_numpy())
                X = np.column_stack([np.ones(m.sum()), np.log(g.loc[m, "HE_wt"]), g.loc[m, "age"]])
                res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                corrA[f"{s}|{l}"] = float(np.corrcoef(A[m], res)[0, 1])
        r["B3_corr_A_logE1RM_resid"] = corrA
        r["B3_between_lift_log_corr"] = sr.log_corr(g)
        med = {}
        tert = pd.qcut(A, 3, labels=["low", "mid", "high"])
        for s in (1, 2):
            for c in (2, 3, 4, 5, 6):
                m = (g.sex == s) & (g.BE5_1 == c)
                med[f"{s}|BE5={c}"] = {l: float(g.loc[m, f"latent_e1rm_{l}_kg"].median()) for l in s2.LIFTS}
            for t in ("low", "mid", "high"):
                m = (g.sex == s).to_numpy() & (tert == t)
                med[f"{s}|FFMres={t}"] = {l: float(g.loc[m, f"latent_e1rm_{l}_kg"].median()) for l in s2.LIFTS}
        r["B5_medians"] = med
        out["runs"][f"rho={rho}"] = r
    b2 = {}
    for rho in [r for r in RHOS if r in gens and r != 0.0]:
        mx = 0.0
        for s in (1, 2):
            for l in s2.LIFTS:
                c = f"latent_e1rm_{l}_kg"
                q0 = np.quantile(gens[0.0].loc[gens[0.0].sex == s, c], [.1, .25, .5, .75, .9])
                q1 = np.quantile(gens[rho].loc[gens[rho].sex == s, c], [.1, .25, .5, .75, .9])
                mx = max(mx, float(np.max(np.abs(q1 - q0) / q0)))
        b2[f"rho={rho}"] = {"max_rel_diff": mx, "pass": mx <= 0.03}
    out["B2"] = b2
    out["note"] = "rho values are engineering sensitivity settings, not Korean estimates; rho=0 remains the default."
    return out, gens


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", type=Path, default=Path("results/knhanes_model_params.json"))
    ap.add_argument("--sp2", type=Path, default=Path("results/v003_1/strength_params_v2.json"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--outdir", type=Path, default=Path("results/v003_2"))
    a = ap.parse_args(argv)
    params = json.loads(a.params.read_text(encoding="utf-8"))
    sp2 = json.loads(a.sp2.read_text(encoding="utf-8"))
    a.outdir.mkdir(parents=True, exist_ok=True)
    pop, _ = pg.generate(params, a.n, DEV)
    res = {"plan": "docs/validation_003_2.md", "n": a.n, "dev_seed": DEV,
           "S_fix": {"value": float(smm.eq_predict("KIM2002_M3", [25.0], [30.0], [1])[0]), "expected": 29.23}}
    res["S_fix"]["pass"] = abs(res["S_fix"]["value"] - 29.23) <= 0.005
    res["smm_dev"], sgens = smm_block(pop, DEV + 13)
    res["P2"] = "BLOCKED: KNHANES 2024 DXA co-observed file not obtained"
    stab = {sc: [] for sc in smm.SMM_SCENARIOS}
    for sd in FINAL:
        p, _ = pg.generate(params, a.n, sd)
        for sc in smm.SMM_SCENARIOS:
            g, m = smm.add_smm_provisional(p, sc, sd + 13)
            ok = bool(((g.SMM_est_provisional_kg > 0) & (g.SMM_est_provisional_kg <= g.FFM + 0.005)).all())
            stab[sc].append({"seed": sd, "S3": ok, "redraw_rate": m["redraw_rate_per_person"],
                             **{f"{s}|{k}": float(np.quantile(g.loc[g.sex == s, "SMM_est_provisional_kg"], q)) if k != "mean" else float(g.loc[g.sex == s, "SMM_est_provisional_kg"].mean())
                                for s in (1, 2) for k, q in (("mean", None), ("p05", .05), ("p50", .5), ("p95", .95))}})
    res["smm_final_seeds"] = {sc: {"per_seed": v, "S3_all_pass": all(x["S3"] for x in v),
                                   "mc_se": {k: float(np.std([x[k] for x in v], ddof=1) / np.sqrt(len(v))) for k in v[0] if "|" in k}}
                              for sc, v in stab.items()}
    res["body_strength"], bgens = body_block(pop, sp2, params, DEV + 7)
    (a.outdir / "smm_body_validation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    sgens["P0"].assign(**{f"rho02_{l}": bgens[0.2][f"latent_e1rm_{l}_kg"] for l in s2.LIFTS if 0.2 in bgens}).to_csv(a.outdir / "dev_sample_smm_body.csv", index=False)
    print(json.dumps({"S_fix": res["S_fix"], "S3": {sc: res["smm_dev"][sc]["S3_pass"] for sc in smm.SMM_SCENARIOS},
                      "S_cov": {sc: res["smm_dev"][sc]["S_cov_pass"] for sc in smm.SMM_SCENARIOS},
                      "B1": res["body_strength"]["B1"], "B2": res["body_strength"]["B2"], "A": res["body_strength"]["A_check"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
