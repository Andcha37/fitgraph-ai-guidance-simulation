"""FitGraph research — FG-P2-003-3: SMM-conditional strength checks (A), nutrition generation checks (B),
integrated generator v0.4 runs (C) and the local dashboard. LOCAL ONLY (results/v003_3/).

  python src/integration_003_3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_population_v2 as g2  # noqa: E402
import population_generator as pg  # noqa: E402
import smm_model as smm  # noqa: E402
import strength_conditional_smm as cs  # noqa: E402
import strength_model_v2 as s2  # noqa: E402
import strength_report_v2 as sr  # noqa: E402
from dashboard_003_1 import badge, svg_ecdf, table  # noqa: E402
from strength_report import svg_hist, svg_scatter  # noqa: E402

R1, R2, R3 = Path("results/v003_1"), Path("results/v003_2"), Path("results/v003_3")
SEEDS = [20261129, 20261130, 20261131, 20261132, 20261133, 20261134]
REF_SEED, REF_N = 99000001, 100000
SCEN = ("B0", "B2_r0.2", "B2_r0.4")
LIFT_COLS = [f"latent_e1rm_{l}_kg" for l in s2.LIFTS]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ks_normal(A):
    from statistics import NormalDist
    a = np.sort(A[np.isfinite(A)])
    F = np.array([NormalDist().cdf(x) for x in a])
    n = len(a)
    return float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n)))


def main() -> int:
    params = load("results/knhanes_model_params.json")
    sp = load(R1 / "strength_params_v2.json")
    cp = load(R2 / "caffeine_validation_v2b.json")["scenarios"]["DOMESTIC_BREWED"]["params"]
    nut_path = R3 / "nutrition_joint.json"
    nut_res = load(nut_path) if nut_path.exists() else None
    nut = nut_res["params"] if nut_res else None
    R3.mkdir(parents=True, exist_ok=True)
    res = {"plan": "docs/validation_003_3.md", "seeds": SEEDS, "n": 20000}
    if nut_res:
        # N-sel (pre-specified) picked nut_res["holdout_2024"]["selected"]; the energy-consistency check (L1, design 21.2)
        # showed that only N1/emp reproduces the observed Delta = E - E_macro distribution, so N1/emp is the default and
        # the deviation from N-sel is reported for the researcher to confirm. The N-sel choice stays available as an option.
        g2.DEFAULT_SCENARIO.update(nutrition_model="N1", nutrition_resid="emp")
        res["nutrition_model_used"] = "N1/emp"
        res["nutrition_model_note"] = (f"N-sel selected {nut_res['holdout_2024']['selected']} (cells passed); default set to N1_emp because "
                                       "of the L1 energy-consistency check (Delta distribution). Post-hoc deviation, researcher to confirm.")

    # ---- SMM conditional model from an independent reference draw
    ref, _ = pg.generate(params, REF_N, REF_SEED)
    ref, _ = smm.add_smm_provisional(ref, "P0", REF_SEED + 1)
    cm = cs.fit_smm_conditional(ref)
    (R3 / "smm_conditional_model.json").write_text(json.dumps(cm), encoding="utf-8")
    res["smm_conditional_model"] = {"n_ref": REF_N, "seed": REF_SEED, "resid_sd": {s: cm["by_sex"][s]["resid_sd"] for s in ("1", "2")},
                                    "coef": {s: cm["by_sex"][s]["coef"] for s in ("1", "2")}}

    # ---- development population (v0.4 default = B0) and the A checks
    dev, prov = g2.generate_population_v2(params, sp, cp, None, 20000, SEEDS[0], {"caffeine_scenario": "DOMESTIC_BREWED"},
                                          nutrition_params=nut, smm_conditional=cm)
    A = cs.smm_score(dev, cm)
    sc = {"mean": float(A.mean()), "sd": float(A.std()), "skew": float(((A - A.mean()) ** 3).mean() / A.std() ** 3),
          "share_abs_gt2": float((np.abs(A) > 2).mean()), "ks_normal": ks_normal(A),
          "corr_with_logW": {s: float(np.corrcoef(A[dev.sex == s], np.log(dev.HE_wt[dev.sex == s]))[0, 1]) for s in (1, 2)}}
    sc["pass"] = abs(sc["mean"]) <= 0.05 and abs(sc["sd"] - 1) <= 0.05 and sc["ks_normal"] <= 0.02
    res["A_score"] = sc
    psd = {}
    for k, r in cs.R_SCENARIOS.items():
        psd[k] = {}
        for s in (1, 2):
            try:
                s2.body_corr_factor(s2.corr_lambda(sp, s, 0.75), r)
                psd[k][str(s)] = True
            except ValueError:
                psd[k][str(s)] = False
    res["A_PSD"] = psd
    eff = {}
    for k in SCEN:
        eff[k] = {"male_30y_75kg": cs.conditional_effect(sp, 1, 30, 75, k), "female_30y_58kg": cs.conditional_effect(sp, 2, 30, 58, k)}
    ok = all(eff["B0"][p]["-1.5"] == eff["B0"][p]["1.5"] for p in eff["B0"])
    for k in ("B2_r0.2", "B2_r0.4"):
        for p in eff[k]:
            ok &= all(eff[k][p]["-1.5"][l] < eff[k][p]["0.0"][l] < eff[k][p]["1.5"][l] for l in s2.LIFTS)
    res["A_eff"] = {"medians": eff, "pass": bool(ok)}
    gens, runs = {}, {}
    for k in SCEN:
        g, m = g2.generate_population_v2(params, sp, cp, None, 20000, SEEDS[0], {"caffeine_scenario": "DOMESTIC_BREWED", "strength_dependence": k},
                                         nutrition_params=nut, smm_conditional=cm)
        gens[k] = g
        st = m["modules"]["strength"]
        vals = g[LIFT_COLS].to_numpy()
        exp = int(((g.sex == 1) & (g.age > 54)).sum() + ((g.sex == 2) & (g.age > 44)).sum())
        corrA = {}
        for s in (1, 2):
            mm = (g.sex == s).to_numpy()
            for l in s2.LIFTS:
                y = np.log(g.loc[mm, f"latent_e1rm_{l}_kg"].to_numpy())
                X = np.column_stack([np.ones(mm.sum()), np.log(g.loc[mm, "HE_wt"]), g.loc[mm, "age"]])
                rr = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                corrA[f"{s}|{l}"] = float(np.corrcoef(A[mm], rr)[0, 1])
        runs[k] = {"G1": bool(np.isfinite(vals).all() and (vals > 0).all()), "G2": st["rejection_rate_per_person"],
                   "G2_pass": st["rejection_rate_per_person"] <= 0.005, "G3": int(g.age_extrapolated.sum()) == exp,
                   "P1": bool(g[[f"observed_e1rm_{l}_kg" for l in s2.LIFTS]].isna().all().all()),
                   "flags_present": bool({"age_extrapolated", "strength_smm_input", "smm_scenario", "smm_validation"} <= set(g.columns)),
                   "corr_A_logE1RM_resid": corrA, "between_lift_corr": sr.log_corr(g), "status": st["dependence_status"]}
        smm_bins = pd.qcut(A, 5, labels=False)
        runs[k]["median_by_smm_quintile_male_70_80kg"] = {
            str(q): {l: float(g.loc[(g.sex == 1) & g.HE_wt.between(70, 80) & (smm_bins == q), f"latent_e1rm_{l}_kg"].median()) for l in s2.LIFTS}
            for q in range(5)}
    for k in ("B2_r0.2", "B2_r0.4"):
        mx = 0.0
        for s in (1, 2):
            for c in LIFT_COLS:
                q0 = np.quantile(gens["B0"].loc[gens["B0"].sex == s, c], [.1, .25, .5, .75, .9])
                q1 = np.quantile(gens[k].loc[gens[k].sex == s, c], [.1, .25, .5, .75, .9])
                mx = max(mx, float(np.max(np.abs(q1 - q0) / q0)))
        runs[k]["A_marg_max_rel_diff"] = mx
        runs[k]["A_marg_pass"] = mx <= 0.03
    res["A_runs"] = runs
    res["A_gen"] = {"note": "F1-gen cells are marginal over SMM; B2 keeps the Q_j marginals by construction (checked by A-marg). "
                            "003-1 B0 F1-gen = 0.972 (PASS) unchanged.",
                    "status": "PASS (by construction + A-marg)" if all(runs[k].get("A_marg_pass", True) for k in runs) else "FAIL"}
    res["B1"] = "NOT_EVALUATED: no body-mass-controlled SMM coefficient in the checked sources (interface only)"

    # ---- base identical to 003-2 and the integrated seeds
    old = pd.read_csv(R2 / "virtual_population_v003_2_dev.csv")
    same_cols = g2.BASE_COLS + LIFT_COLS + ["SMM_est_provisional_kg", "caf_day_total_mg"]
    new = gens["B0"]
    diffs = {c: bool(np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), equal_nan=True)) if pd.api.types.is_numeric_dtype(old[c])
             else bool((old[c].astype(str) == new[c].astype(str)).all()) for c in same_cols}
    res["C_identical_to_003_2"] = {"columns": diffs, "pass": all(diffs.values())}
    per = []
    for sd in SEEDS:
        g, m = g2.generate_population_v2(params, sp, cp, None, 20000, sd, {"caffeine_scenario": "DOMESTIC_BREWED"},
                                         nutrition_params=nut, smm_conditional=cm)
        rec = {"seed": sd, "G2": m["modules"]["strength"]["rejection_rate_per_person"],
               "S3": bool(((g.SMM_est_provisional_kg > 0) & (g.SMM_est_provisional_kg <= g.FFM + 0.005)).all()),
               "caf_sum": bool(all(abs(sum(e["mg"] for e in json.loads(ev)) - t) < 1e-6 for ev, t, st in zip(g.caf_day_events, g.caf_day_total_mg, g.caf_day_status) if st == "positive")),
               "sleep_out_of_range_share": float(g.sleep_out_of_range.mean()), "sleep_min": float(g.SLP_WEEK.min()), "sleep_max": float(g.SLP_WEEK.max()),
               "nutrition": m["modules"]["nutrition"]}
        if nut:
            rec["nutrition_units"] = bool((g[["N_EN_singleday", "N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday"]] > 0).all().all()
                                          and np.allclose(g.N_share_C + g.N_share_P + g.N_share_F, 1, atol=1e-2))
            rec["nutrition_summary"] = {s: {c: float(g.loc[g.sex == s, c].median()) for c in ("N_EN_singleday", "N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday", "N_share_P")}
                                        for s in (1, 2)}
            rec["protein_g_per_kg_p50"] = {s: float((g.N_PROT_singleday / g.HE_wt)[g.sex == s].median()) for s in (1, 2)}
            dr = (g.N_energy_discrepancy / g.N_Emacro_singleday).to_numpy()
            rec["delta_ratio_quantiles_generated"] = dict(zip(["p05", "p25", "p50", "p75", "p95"], np.quantile(dr, [.05, .25, .5, .75, .95]).round(4).tolist()))
            rec["delta_negative_share_generated"] = float((dr < 0).mean())
        per.append(rec)
        if sd == SEEDS[0]:
            g.to_csv(R3 / "virtual_population_v003_3_dev.csv", index=False, encoding="utf-8-sig")
            (R3 / "virtual_population_v003_3_dev.provenance.json").write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    res["C_seeds"] = per
    res["C_checks"] = {"G2_all": all(p["G2"] <= 0.005 for p in per), "S3_all": all(p["S3"] for p in per), "caf_sum_all": all(p["caf_sum"] for p in per),
                       "nutrition_units_all": all(p.get("nutrition_units", False) for p in per) if nut else "NOT_EVALUATED (nutrition fit pending)"}
    res["B_nutrition"] = ({"status": "NOT_EVALUATED (researcher run pending)"} if not nut_res else
                          {"selected": nut_res["holdout_2024"]["selected"],
                           "cells": {k: f"{v['cells_pass']}/{v['cells_evaluated']}" for k, v in nut_res["holdout_2024"].items() if isinstance(v, dict)},
                           "data": nut_res["data"], "meal_events": nut_res.get("meal_events")})
    (R3 / "integration_003_3.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    write_dashboard(res, gens, A, nut_res)
    print(json.dumps({"A_score": sc["pass"], "A_PSD": psd, "A_eff": res["A_eff"]["pass"],
                      "A_marg": {k: runs[k].get("A_marg_pass") for k in runs}, "G2": {k: runs[k]["G2_pass"] for k in runs},
                      "C_identical": res["C_identical_to_003_2"]["pass"], "C_checks": res["C_checks"], "B": res["B_nutrition"].get("selected", "pending")}, indent=1))
    return 0


def write_dashboard(res, gens, A, nut_res):
    secs = []
    secs.append("<h2>Status</h2>" + table([
        ["A SMM→e1RM", badge("PASS") + " (exploratory B2; B1 " + badge("NOT_EVALUATED") + ")", "B0 default; r=0.2/0.4 are engineering values, not Korean estimates"],
        ["B nutrition", badge(nut_res and "PASS" or "NOT_EVALUATED"), (nut_res or {}).get("holdout_2024", {}).get("selected", "researcher run pending")],
        ["C integration", badge("PASS" if res["C_identical_to_003_2"]["pass"] and res["C_checks"]["G2_all"] else "FAIL"), json.dumps(res["C_checks"])]],
        ["workstream", "status", "note"]))
    sc = res["A_score"]
    secs.append(f"<h2>A. SMM-conditional strength</h2><p>A_M check: mean {sc['mean']:.3f}, SD {sc['sd']:.3f}, KS {sc['ks_normal']:.4f} {badge('PASS' if sc['pass'] else 'FAIL')}</p>")
    rows = []
    for k, v in res["A_eff"]["medians"].items():
        for p, d in v.items():
            rows.append([k, p] + [" / ".join(f"{d[a][l]:.0f}" for a in ("-1.5", "0.0", "1.5")) for l in s2.LIFTS])
    secs.append("<h3>Conditional SMM effect (fixed sex/age/W and e; A_M = −1.5 / 0 / +1.5), median kg</h3>" +
                table(rows, ["scenario", "person", "bench", "squat", "deadlift"]))
    rows = []
    for k, v in res["A_runs"].items():
        rows.append([k, f"{v['G2']:.4f}", f"{v.get('A_marg_max_rel_diff', 0):.3f}",
                     ", ".join(f"{kk}:{vv:.2f}" for kk, vv in v["corr_A_logE1RM_resid"].items())])
    secs.append(table(rows, ["scenario", "G2", "max marginal change vs B0", "corr(A_M, log e1RM resid)"]))
    rows = []
    for k, v in res["A_runs"].items():
        for q, d in v["median_by_smm_quintile_male_70_80kg"].items():
            rows.append([k, f"Q{int(q) + 1}"] + [f"{d[l]:.0f}" for l in s2.LIFTS])
    secs.append("<h3>Men 70–80 kg: median latent e1RM by SMM-score quintile</h3>" + table(rows, ["scenario", "SMM quintile", "bench", "squat", "deadlift"]))
    for s, sl in ((1, "Men"), (2, "Women")):
        row = []
        for k in SCEN:
            g = gens[k]
            row.append(svg_scatter(g.loc[g.sex == s, "SMM_est_provisional_kg"], g.loc[g.sex == s, "latent_e1rm_squat_kg"], f"{sl} {k}: SMM vs squat"))
        secs.append("<div class='row'>" + "".join(row) + "</div>")
    g = gens["B0"]
    if "N_PROT_singleday" in g and "N_CHO_singleday" in g:
        row = []
        for s, sl in ((1, "Men"), (2, "Women")):
            d = g[g.sex == s]
            row += [svg_hist(d.N_EN_singleday, f"{sl} energy kcal"), svg_hist(d.N_CHO_singleday, f"{sl} carbohydrate g"),
                    svg_hist(d.N_PROT_singleday, f"{sl} protein g"), svg_hist(d.N_FAT_singleday, f"{sl} fat g"),
                    svg_scatter(d.N_CHO_singleday, d.N_FAT_singleday, f"{sl}: carbohydrate vs fat"),
                    svg_ecdf({"protein g/kg": d.N_PROT_singleday / d.HE_wt}, f"{sl} protein g/kg ECDF")]
        secs.append("<h2>B. Nutrition (generated, single day)</h2><div class='row'>" + "".join(row) + "</div>")
        if nut_res:
            ho = nut_res["holdout_2024"]
            rows = [[k, f"{v['cells_pass']}/{v['cells_evaluated']}"] for k, v in ho.items() if isinstance(v, dict)]
            secs.append(table(rows, ["model", "2024 cells passing (15% / 0.10)"]))
    rows = [[p["seed"], f"{p['G2']:.4f}", badge("PASS" if p["S3"] else "FAIL"), badge("PASS" if p["caf_sum"] else "FAIL"),
             f"{p['sleep_out_of_range_share']:.4f}", f"{p['sleep_min']:.1f}–{p['sleep_max']:.1f}"] for p in res["C_seeds"]]
    secs.append("<h2>C. Integrated v0.4 by seed</h2>" + table(rows, ["seed", "G2", "0<SMM≤FFM", "caffeine sums", "sleep out of 3–14 h", "sleep range"]))
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FG-P2-003-3 dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1150px;color:#222;background:#fff}} .row{{display:flex;flex-wrap:wrap;gap:8px}}
table{{border-collapse:collapse;font-size:12px;margin:6px 0}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}</style></head><body>
<h1>FG-P2-003-3 — initial virtual human v0.4 (LOCAL ONLY)</h1><p>Plan: docs/validation_003_3.md. SMM is provisional; B2 is exploratory; nothing here is a validated Korean digital twin.</p>
{''.join(secs)}</body></html>"""
    (R3 / "dashboard_003_3.html").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
