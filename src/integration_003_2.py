"""FitGraph research — FG-P2-003-2: integrated generation (n=20,000; development seed + 5 final seeds),
before/after comparison (003-1 configuration vs 003-2 default) and the local dashboard. LOCAL ONLY.

  python src/integration_003_2.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_population_v2 as g2  # noqa: E402
import strength_model_v2 as s2  # noqa: E402
from dashboard_003_1 import badge, svg_ecdf, table  # noqa: E402
from strength_report import svg_hist, svg_scatter  # noqa: E402

R1, R2 = Path("results/v003_1"), Path("results/v003_2")
SEEDS = [20261129, 20261130, 20261131, 20261132, 20261133, 20261134]
BEFORE = {"smm_scenario": "none", "strength_dependence": "athlete", "caffeine": ("v003_1", "BREWED")}
AFTER = {"smm_scenario": "P0", "strength_dependence": "athlete", "caffeine": ("v003_2", "DOMESTIC_BREWED")}
VARS = ["HE_wt", "FM", "FFM", "ALM", "SMM_est_provisional_kg", "SMM_pct_provisional", "latent_e1rm_bench_kg",
        "latent_e1rm_squat_kg", "latent_e1rm_deadlift_kg", "caf_day_total_mg"]
LABEL = {"HE_wt": "Weight (kg)", "FM": "Fat mass (kg)", "FFM": "FFM (kg)", "ALM": "ALM (kg)", "SMM_est_provisional_kg": "SMM provisional (kg)",
         "SMM_pct_provisional": "SMM% provisional", "latent_e1rm_bench_kg": "Bench latent e1RM", "latent_e1rm_squat_kg": "Squat latent e1RM",
         "latent_e1rm_deadlift_kg": "Deadlift latent e1RM", "caf_day_total_mg": "Caffeine (mg/day)"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def caf_params(tag, label):
    f = R1 / "caffeine_validation_v2.json" if tag == "v003_1" else R2 / "caffeine_validation_v2b.json"
    return load(f)["scenarios"][label]["params"]


def summ(df: pd.DataFrame) -> dict:
    out = {}
    for s in (1, 2):
        d = df[df.sex == s]
        for v in VARS:
            x = d[v].to_numpy(float)
            if v == "caf_day_total_mg":
                x = x[d.caf_day_status == "positive"]
            x = x[np.isfinite(x)]
            if len(x):
                out[f"{s}|{v}"] = {"mean": float(x.mean()), **{f"p{int(q * 100):02d}": float(np.quantile(x, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
        out[f"{s}|caf_consumer_share"] = float((d.caf_day_status == "positive").mean())
    return out


def run(cfg, seed, params, sp):
    cp = caf_params(*cfg["caffeine"])
    df, prov = g2.generate_population_v2(params, sp, cp, None, 20000, seed,
                                         {"smm_scenario": cfg["smm_scenario"], "strength_dependence": cfg["strength_dependence"],
                                          "caffeine_scenario": cfg["caffeine"][1]})
    return df, prov


def corr_table(df):
    cols = ["HE_wt", "FFM", "ALM", "SMM_est_provisional_kg", "latent_e1rm_bench_kg", "latent_e1rm_squat_kg", "latent_e1rm_deadlift_kg", "caf_day_total_mg"]
    out = {}
    for s in (1, 2):
        d = df[df.sex == s][cols].copy()
        out[str(s)] = d.corr(method="spearman").round(3).to_dict()
    return out


def main() -> int:
    params = load("results/knhanes_model_params.json")
    sp = load(R1 / "strength_params_v2.json")
    R2.mkdir(parents=True, exist_ok=True)
    res = {"before_config": {**BEFORE, "caffeine": list(BEFORE["caffeine"])}, "after_config": {**AFTER, "caffeine": list(AFTER["caffeine"])},
           "seeds": SEEDS, "n": 20000, "per_seed": [], "checks": {}}
    dev_after = dev_before = None
    for sd in SEEDS:
        a, pa = run(AFTER, sd, params, sp)
        rec = {"seed": sd, "after": summ(a),
               "strength_G2": pa["modules"]["strength"]["rejection_rate_per_person"],
               "smm_redraws": pa["modules"]["smm_provisional"]["redraws"],
               "S3": bool(((a.SMM_est_provisional_kg > 0) & (a.SMM_est_provisional_kg <= a.FFM + 0.005)).all()),
               "verified_smm_null": bool(a.SMM_kg.isna().all()),
               "caf_events_conserve": bool(all(abs(sum(e["mg"] for e in json.loads(ev)) - t) < 1e-6
                                               for ev, t, st in zip(a.caf_day_events, a.caf_day_total_mg, a.caf_day_status) if st == "positive"))}
        if sd == SEEDS[0]:
            b, _ = run(BEFORE, sd, params, sp)
            rec["before"] = summ(b)
            dev_after, dev_before = a, b
            base_same = a[g2.BASE_COLS].equals(b[g2.BASE_COLS]) and a[[f"latent_e1rm_{l}_kg" for l in s2.LIFTS]].equals(b[[f"latent_e1rm_{l}_kg" for l in s2.LIFTS]])
            res["checks"]["base_and_strength_identical_before_after"] = bool(base_same)
            a.to_csv(R2 / "virtual_population_v003_2_dev.csv", index=False, encoding="utf-8-sig")
            (R2 / "virtual_population_v003_2_dev.provenance.json").write_text(json.dumps(pa, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            res["spearman_after_dev"] = corr_table(a)
        res["per_seed"].append(rec)
    fin = [r for r in res["per_seed"] if r["seed"] != SEEDS[0]]
    res["checks"].update({"G2_all": all(r["strength_G2"] <= 0.005 for r in res["per_seed"]),
                          "S3_all": all(r["S3"] for r in res["per_seed"]), "verified_smm_null_all": all(r["verified_smm_null"] for r in res["per_seed"]),
                          "caffeine_events_conserve_all": all(r["caf_events_conserve"] for r in res["per_seed"])})
    stab = {}
    for k in fin[0]["after"]:
        if isinstance(fin[0]["after"][k], dict):
            for q in ("mean", "p50"):
                v = np.array([r["after"][k][q] for r in fin])
                stab[f"{k}|{q}"] = {"mean": float(v.mean()), "mc_se": float(v.std(ddof=1) / np.sqrt(len(v)))}
    res["final_seed_stability"] = stab
    (R2 / "integration_003_2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    write_dashboard(res, dev_before, dev_after)
    print(json.dumps(res["checks"], indent=1))
    return 0


# ---------------------------------------------------------------- dashboard
def write_dashboard(res, before, after):
    sb = load(R2 / "smm_body_validation.json")
    cv = load(R2 / "caffeine_validation_v2b.json")
    gb = load(R2 / "grip_bodycomp_2022.json")["result"]
    secs = []
    secs.append("<h2 id='overview'>Status by workstream</h2>" + table([
        ["SMM", badge("PROVISIONAL"), "Kim 2002 M3 (researcher-provided coefficients, not opened by Claude) with P0 identity link; P2 " + badge("BLOCKED")],
        ["Caffeine", badge("PASS"), "Domestic v2b (K-FIND americano; KCA coffee-mix range, researcher-provided) — 2024 holdout re-used, not a new independent test"],
        ["Strength", badge("PASS"), "003-1 Q_T1 unchanged; body-score copula ρ=0.2/0.4 = sensitivity only"],
        ["Integration", badge("PASS" if all(res["checks"].values()) else "FAIL"), json.dumps(res["checks"])]], ["workstream", "status", "note"]))
    # before / after
    d0, d1 = res["per_seed"][0]["before"], res["per_seed"][0]["after"]
    rows = []
    for k in d1:
        if isinstance(d1[k], dict):
            b = d0.get(k)
            rows.append([k, f"{b['p50']:.1f}" if b else "—", f"{d1[k]['p50']:.1f}", f"{b['mean']:.1f}" if b else "—", f"{d1[k]['mean']:.1f}"])
        else:
            rows.append([k, f"{d0[k]:.3f}", f"{d1[k]:.3f}", "", ""])
    secs.append("<h2 id='beforeafter'>Before (003-1 config) vs after (003-2 default), seed 20261129, n=20,000</h2>"
                "<p>Before: no SMM, USDA caffeine mapping. After: SMM P0 provisional, domestic caffeine mapping. Base population and strength are identical (checked).</p>"
                + table(rows, ["sex|variable", "p50 before", "p50 after", "mean before", "mean after"]))
    # distributions
    for s, sl in ((1, "Men"), (2, "Women")):
        a = after[after.sex == s]
        hs = [svg_hist(a[v].dropna(), f"{sl} — {LABEL[v]}") for v in ["HE_wt", "FM", "FFM", "ALM", "SMM_est_provisional_kg", "SMM_pct_provisional"]]
        hs += [svg_hist(a[f"latent_e1rm_{l}_kg"], f"{sl} — {LABEL[f'latent_e1rm_{l}_kg']}") for l in s2.LIFTS]
        cpos = a.loc[a.caf_day_status == "positive", "caf_day_total_mg"]
        cb = before[(before.sex == s) & (before.caf_day_status == "positive")].caf_day_total_mg
        hs.append(svg_ecdf({"before (USDA)": cb, "after (domestic)": cpos}, f"{sl} — caffeine ECDF (consumers)"))
        secs.append(f"<h3>{sl}: distributions (after)</h3><div class='row'>{''.join(hs)}</div>")
        secs.append("<div class='row'>" + svg_scatter(a.FFM, a.SMM_est_provisional_kg, f"{sl}: FFM vs SMM (provisional)")
                    + svg_scatter(a.SMM_est_provisional_kg, a.latent_e1rm_bench_kg, f"{sl}: SMM vs bench (ρ=0)")
                    + svg_scatter(a.HE_wt, a.caf_day_total_mg.fillna(0), f"{sl}: weight vs caffeine") + "</div>")
    # SMM scenarios
    smm = sb["smm_dev"]
    rows = []
    for sc in ("P0", "P1", "P1_EXT"):
        for s in ("1", "2"):
            x = smm[sc][f"sex{s}"]
            rows.append([sc, s, f"{x['SMM_kg']['p05']:.1f} / {x['SMM_kg']['p50']:.1f} / {x['SMM_kg']['p95']:.1f}",
                         f"{x['SMM_pct']['p05']:.1f} / {x['SMM_pct']['p50']:.1f} / {x['SMM_pct']['p95']:.1f}", badge("PASS" if smm[sc]["S3_pass"] else "FAIL")])
    secs.append("<h2 id='smm'>SMM provisional scenarios</h2><p>S-fix (Kim M3, ALST 25 kg, 30 y, male) = "
                f"{sb['S_fix']['value']:.2f} kg {badge('PASS' if sb['S_fix']['pass'] else 'FAIL')}. P2: {badge('BLOCKED')}. "
                "Values are UNVALIDATED_TRANSFER estimates, not MRI-validated, and the verified SMM column stays null.</p>"
                + table(rows, ["scenario", "sex", "SMM kg p5/p50/p95", "SMM% p5/p50/p95", "0<SMM≤FFM"]))
    cmp_ = sb["smm_dev"]["S_cmp_mean_differences_kg"]
    secs.append("<h3>Equation and link spread (mean difference vs Kim M3 with P0 input, kg)</h3>" +
                table([[k, f"{v['overall']:.2f}", f"{v['1|18-29']:.2f}", f"{v['1|60-64']:.2f}", f"{v['2|18-29']:.2f}", f"{v['2|60-64']:.2f}"] for k, v in cmp_.items()],
                      ["comparison", "overall", "M 18–29", "M 60–64", "F 18–29", "F 60–64"]))
    # body-strength
    bs = sb["body_strength"]
    rows = [[k, json.dumps(bs["B1"][k]), f"{v.get('G2', float('nan')):.4f}",
             ", ".join(f"{kk}:{vv:.2f}" for kk, vv in v.get("B3_corr_A_logE1RM_resid", {}).items()),
             f"{bs['B2'].get(k, {}).get('max_rel_diff', 0):.3f}"] for k, v in bs["runs"].items()]
    secs.append("<h2 id='body'>Strength × body composition (sensitivity, not evidence)</h2>" +
                table(rows, ["ρ", "PSD (by sex)", "G2", "corr(A, log e1RM residual)", "B2 max marginal change"]))
    med = bs["runs"]["rho=0.4"]["B5_medians"]
    med0 = bs["runs"]["rho=0.0"]["B5_medians"]
    secs.append(table([[k, " / ".join(f"{med0[k][l]:.0f}" for l in s2.LIFTS), " / ".join(f"{med[k][l]:.0f}" for l in s2.LIFTS)] for k in med],
                      ["group", "ρ=0 bench/squat/dead", "ρ=0.4 bench/squat/dead"]))
    rows = []
    for s in ("1", "2"):
        for m in ("M0", "M1", "M2", "M3"):
            rows.append([s, m, f"{gb[s][m]['cv_rmse_psu5']:.4f}", f"{gb[s][m]['condition_number']:.1f}", json.dumps(gb[s][m]["vif"])])
    secs.append("<h3>KNHANES 2022 grip (log) — observed relation (not three-lift coefficients)</h3>" + table(rows, ["sex", "model", "PSU-CV RMSE", "cond.", "VIF"]) +
                "<p>Partial R²: " + "; ".join(f"sex {s}: " + ", ".join(f"{k} {v:.3f}" for k, v in gb[s]["partial_R2"].items()) for s in ("1", "2")) + "</p>")
    # caffeine
    rows = []
    for k, b in cv["scenarios"].items():
        d = b["descriptive_2022_2024"]
        h = b.get("holdout", {})
        rows.append([k, f"{d['consumer_share_definite']:.3f}", f"{d['mean_mg_all_definite']:.1f}", f"{d['positive_mg']['p50']:.0f}", f"{d['positive_mg']['p90']:.0f}",
                     b.get("selection", {}).get("chosen", "—"), badge(h["verdict"]) if "verdict" in h else "—",
                     ", ".join(f"{m}:{v['caffeine_share']:.2f}" for m, v in b["by_match_type"].items())])
    secs.append("<h2 id='caffeine'>Caffeine mapping before/after</h2>" + table(rows, ["scenario", "consumer share", "mean mg/day", "consumer p50", "p90",
                                                                                     "family", "2024 holdout", "caffeine share by match_type"]))
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FG-P2-003-2 dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1150px;color:#222;background:#fff}} .row{{display:flex;flex-wrap:wrap;gap:8px}}
table{{border-collapse:collapse;font-size:12px;margin:6px 0}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}} nav a{{margin-right:12px}}</style></head><body>
<h1>FG-P2-003-2 — initial virtual human with provisional SMM (LOCAL ONLY)</h1>
<p>Plan: docs/validation_003_2.md. Provisional = explicit unvalidated transfer assumption; verified values are not available in this task.</p>
<nav><a href="#overview">Status</a><a href="#beforeafter">Before/after</a><a href="#smm">SMM</a><a href="#body">Strength×body</a><a href="#caffeine">Caffeine</a></nav>
{''.join(secs)}</body></html>"""
    (R2 / "dashboard_003_2.html").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
