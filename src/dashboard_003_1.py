"""FitGraph research — FG-P2-003-1: local integrated HTML dashboard (inline SVG, no libraries).
LOCAL ONLY: it shows aggregates and synthetic draws built from restricted parameters.

  python src/dashboard_003_1.py   ->  results/v003_1/dashboard_003_1.html
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strength_report import svg_hist, svg_scatter  # noqa: E402
import strength_model_v2 as s2  # noqa: E402

R = Path("results/v003_1")
NAMES = {"bench": "Bench press", "squat": "Back squat", "deadlift": "Deadlift"}


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def badge(v):
    v = str(v)
    col = {"PASS": "#2e7d32", "FAIL": "#c62828", "BLOCKED": "#6a1b9a", "NOT_EVALUATED": "#757575"}.get(v.split()[0], "#455a64")
    return f'<span style="background:{col};color:#fff;border-radius:3px;padding:1px 6px;font-size:11px">{html.escape(v)}</span>'


def table(rows, head):
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def svg_ecdf(series: dict, title, width=330, height=170):
    allv = np.concatenate([np.asarray(v, float) for v in series.values()])
    lo, hi = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
    cols = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    paths = ""
    for i, (lab, v) in enumerate(series.items()):
        v = np.sort(np.asarray(v, float))
        x = np.linspace(lo, hi, 120)
        y = np.searchsorted(v, x) / len(v)
        pts = " ".join(f"{30 + (a - lo) / (hi - lo) * (width - 40):.1f},{height - 25 - b * (height - 45):.1f}" for a, b in zip(x, y))
        paths += f'<polyline fill="none" stroke="{cols[i % 4]}" stroke-width="1.5" points="{pts}"/>'
        paths += f'<text x="{width - 120}" y="{30 + 12 * i}" font-size="10" fill="{cols[i % 4]}">{html.escape(lab)}</text>'
    return (f'<svg width="{width}" height="{height}"><text x="30" y="14" font-size="11" font-weight="600">{html.escape(title)}</text>{paths}'
            f'<text x="30" y="{height - 8}" font-size="10">{lo:.0f}</text><text x="{width - 10}" y="{height - 8}" font-size="10" text-anchor="end">{hi:.0f} kg</text></svg>')


def strength_section(v, sp2):
    out = ["<h2 id='strength'>A. Strength (latent e1RM)</h2>"]
    mm = v["main_model"]
    out.append(f"<p>Main model by the pre-specified rule: <b>{mm['model']}</b> ({html.escape(mm['reason'])}); λ={mm['lambda']}, {mm['age_scenario']}.</p>")
    dv = v["development"]
    rows = []
    for m in s2.MODELS:
        fk = dv["F1_knots"].get("L0" if m == "L0" else ("L1" if m == "L1" else "Q"), {})
        rows.append([m, f"{fk.get('share_cells_le_5pct', float('nan')):.3f}" if "share_cells_le_5pct" in fk else "construction",
                     f"{dv['F1_gen'][m]['share_cells_le_5pct']:.3f} " + badge("PASS" if dv["F1_gen"][m]["pass"] else "FAIL"),
                     f"{dv['F1_gen'][m]['max_rel_err']:.3f}",
                     f"{dv['population'][m]['G2']['rejection_rate_per_person']:.4f} " + badge("PASS" if dv["population"][m]["G2"]["pass"] else "FAIL"),
                     f"{max(x['max'] for x in dv['X3'][m]['cells'].values()):.3f}"])
    out.append("<h3>Candidate comparison (development seed 20261129, n=20,000)</h3>" +
               table(rows, ["model", "F1 knots share ≤5%", "F1-gen share ≤5%", "F1-gen worst", "G2 reject/n", "X3 worst rel. err"]))
    L = dv["F1_LOO"]
    out.append(table([[m, L[m]["interior_cells"], f"{L[m]['share_le_5pct']:.2f}", f"{L[m]['share_le_10pct']:.2f}", f"{L[m]['mean_rel_err_unweighted']:.4f}",
                       f"{L[m]['edge_cells_extrapolation']['mean_rel_err']:.4f}"] for m in ("L1", "Q")],
                     ["leave-one-out", "interior cells", "share ≤5%", "share ≤10%", "mean rel. err", "edge (extrapolation) mean err"]))
    fe = v["final_evaluation"]
    out.append("<h3>Final evaluation (5 independent seeds)</h3>" + table(
        [[f["seed"], f"{f['F1_gen_share']:.3f}", f"{f['G2_per_person']:.4f}", f"{f['G2_per_proposal']:.4f}", badge("PASS" if f["G3"] else "FAIL"), badge("PASS" if f["P1"] else "FAIL")]
         for f in fe["per_seed"]], ["seed", "F1-gen share", "G2 reject/n", "reject/proposals", "G3", "P1"]) +
        "<p>" + " ".join(f"{k}: {badge(x)}" for k, x in fe["verdict"].items()) + "</p>")
    gen = pd.read_csv(R / "strength_v2_dev_sample.csv")
    for s, sl in ((1, "Men"), (2, "Women")):
        row = []
        for l in s2.LIFTS:
            q = np.exp(sp2["marginals"]["lifts"][l][str(s)]["sex_logq"])
            row.append(svg_hist(gen.loc[gen.sex == s, f"latent_e1rm_{l}_kg"], f"{sl} — {NAMES[l]}", lines=((q[1], "GymStreak p50", "#E45756"), (q[3], "p90", "#F58518"))))
        out.append(f"<h3>{sl}: generated distributions (KNHANES bodyweights)</h3><div class='row'>{''.join(row)}</div>")
        ecd = [svg_ecdf({f"{lo}-{hi}": gen.loc[(gen.sex == s) & gen.age.between(lo, hi), f"latent_e1rm_{l}_kg"] for lo, hi in ((18, 29), (30, 39), (40, 49), (50, 64))},
                        f"{sl} {NAMES[l]} ECDF by age band") for l in s2.LIFTS]
        out.append("<div class='row'>" + "".join(ecd) + "</div>")
        out.append("<div class='row'>" + svg_scatter(gen.loc[gen.sex == s, "latent_e1rm_squat_kg"], gen.loc[gen.sex == s, "latent_e1rm_deadlift_kg"], f"{sl}: squat vs deadlift")
                   + svg_scatter(gen.loc[gen.sex == s, "latent_e1rm_bench_kg"], gen.loc[gen.sex == s, "latent_e1rm_squat_kg"], f"{sl}: bench vs squat")
                   + svg_scatter(gen.loc[gen.sex == s, "HE_wt"], gen.loc[gen.sex == s, "latent_e1rm_bench_kg"], f"{sl}: bodyweight vs bench") + "</div>")
    d = dv["population"][mm["model"]]["describe"]
    out.append("<h3>Quantiles (kg; p5/p10/p95/p99 are tail ASSUMPTIONS)</h3>" + table(
        [[k, f"{x['mean']:.1f}", f"{x['sd']:.1f}"] + [f"{x[q]:.1f}" for q in ("p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99")] for k, x in d.items()],
        ["sex|lift", "mean", "SD", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]))
    g3 = dv["population"][mm["model"]]["G3"]
    out.append(f"<p>Age-extrapolated share {g3['share']:.1%}; bodyweight-extrapolated share: " +
               ", ".join(f"{k} {x:.1%}" for k, x in g3["bw_extrapolated_share"].items()) + ".</p>")
    ag = v["age_scenarios"]
    rows = []
    for k in ag["AGE_NEAREST"]["by_sex_age"]:
        rows.append([k] + [" / ".join(f"{ag[sc]['by_sex_age'][k][l]:.0f}" for l in s2.LIFTS) for sc in s2.AGE_SCEN])
    out.append("<h3>Age scenarios: median bench / squat / deadlift (kg)</h3>" + table(rows, ["sex|age"] + list(s2.AGE_SCEN)))
    out.append("<h3>Copula: generated log correlation by λ (men)</h3>" + table(
        [[k, json.dumps(x["1"])] for k, x in v["C2"].items() if k.startswith("lambda")], ["λ", "3×3 (bench, squat, deadlift)"]))
    return "".join(out)


def caffeine_section(cv):
    out = ["<h2 id='caffeine'>B. Caffeine</h2>"]
    if not cv:
        return "".join(out) + "<p>" + badge("NOT_EVALUATED") + " researcher run of <code>caffeine_v2.py run</code> pending.</p>"
    b = cv["scenarios"]["BREWED"]
    cov = b["coverage"]
    out.append(f"<p>Caffeine-possible records with content or verified zero: <b>{cov['candidate_records_with_content_or_zero']:.1%}</b> (target 95%: {badge('PASS' if cov['target_95pct_met'] else 'FAIL')}).</p>")
    if isinstance(b.get("holdout"), dict) and "verdict" in b["holdout"]:
        h = b["holdout"]
        out.append(f"<p>Selected family: <b>{b['selection']['chosen']}</b>. 2024 holdout: {badge(h['verdict'])}</p>")
        out.append(table([["consumer share", f"{h['consumer_share']['model']:.3f}", f"{h['consumer_share']['observed']:.3f}", f"{h['consumer_share']['abs_err_pp']:.1f} pp", badge("PASS" if h['consumer_share']['pass'] else "FAIL")],
                          ["mean mg/day", f"{h['mean_mg_all']['model']:.1f}", f"{h['mean_mg_all']['observed']:.1f}", f"{h['mean_mg_all']['rel_err']:.1%}", badge("PASS" if h['mean_mg_all']['pass'] else "FAIL")],
                          ["consumer p25/50/75/90", " / ".join(f"{x:.0f}" for x in h['consumer_quantiles']['model']), " / ".join(f"{x:.0f}" for x in h['consumer_quantiles']['observed']),
                           " / ".join(f"{x:.0%}" for x in h['consumer_quantiles']['rel_err']), badge("PASS" if h['consumer_quantiles']['pass'] else "FAIL")]],
                         ["metric", "model", "2024 observed", "error", "result"]))
    ev = b.get("events", {})
    if "event_hour_bin_p" in ev:
        out.append("<h3>Event time distribution</h3>" + table([[k, f"{x:.1%}", f"{ev['mg_by_hour_bin_share'][k]:.1%}"] for k, x in ev["event_hour_bin_p"].items()],
                                                             ["hour bin", "share of events", "share of mg"]))
    return "".join(out)


def smm_section(sv):
    out = ["<h2 id='smm'>C. Whole-body SMM</h2>"]
    if not sv:
        return "".join(out) + "<p>" + badge("NOT_EVALUATED") + "</p>"
    out.append("<p>" + badge(sv["status"]) + " " + html.escape(sv["equation"]["blocked_reason"]) + "; " + html.escape(sv["link_bia_to_dxa"]["blocked_reason"]) + ".</p>")
    out.append(table([[k, badge(x)] for k, x in sv["checks"].items()], ["check", "status"]))
    out.append("<p>SMM and SMM% are null for every generated person. FFM and ALM are not used in their place.</p>")
    return "".join(out)


def population_section(pv):
    out = ["<h2 id='population'>D. Population regression (003 criteria on the v2 base)</h2>"]
    if pv:
        out.append(table([[k, badge(x)] for k, x in pv["summary"].items()], ["check", "result"]))
    pf = load(R / "popfit_v2.json")
    out.append("<p>D-RT / D-W: " + (badge("NOT_EVALUATED") + " researcher run of <code>fitgraph_knhanes_popfit_v2.py</code> pending." if not pf else
                                    f"D-RT adopt={pf['D_RT']['adopt']}, D-W adopt={pf['D_W']['adopt']}") + "</p>")
    return "".join(out)


def main() -> int:
    v, sp2 = load(R / "strength_validation_v2.json"), load(R / "strength_params_v2.json")
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FG-P2-003-1 dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1150px;color:#222;background:#fff}} .row{{display:flex;flex-wrap:wrap;gap:8px}}
table{{border-collapse:collapse;font-size:12px;margin:6px 0}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}} nav a{{margin-right:12px}}</style></head><body>
<h1>FG-P2-003-1 — initial virtual human: strength, caffeine, SMM, integration (LOCAL ONLY)</h1>
<p>Plan: docs/validation_003_1.md. Thresholds are engineering quality targets, not medical criteria. Not a statement about the Korean population's strength.</p>
<nav><a href="#strength">Strength</a><a href="#caffeine">Caffeine</a><a href="#smm">SMM</a><a href="#population">Population</a></nav>
{strength_section(v, sp2) if v else ''}{caffeine_section(load(R / 'caffeine_validation_v2.json'))}{smm_section(load(R / 'smm_validation.json'))}
{population_section(load(R / 'population_validation_v2.json'))}</body></html>"""
    (R / "dashboard_003_1.html").write_text(doc, encoding="utf-8")
    print(f"Wrote {R / 'dashboard_003_1.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
