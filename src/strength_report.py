"""FitGraph research — FG-P2-003 Task B: validate the strength module against
docs/strength_validation_criteria.md and write a local HTML visualisation.

Inputs: results/strength_params.json (public-data fit), results/knhanes_model_params.json
(aggregate KNHANES parameters, used for generated bodyweights) and, optionally,
results/knhanes_model_params.json grip cells. Output is local only (results/ is git-ignored).
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population_generator as pg  # noqa: E402
import strength_model as sm  # noqa: E402

COVER = {1: (18, 54), 2: (18, 44)}  # GymStreak age coverage per sex


def checks(sp: dict, gen: pd.DataFrame, meta: dict) -> dict:
    cells = pd.DataFrame(sp["marginals"]["cells"])
    out = {}
    share = float((cells.max_rel_err <= 0.05).mean())
    out["F1"] = {"share_cells_le_5pct": share, "n_cells": int(len(cells)), "max_rel_err": float(cells.max_rel_err.max()),
                 "worst": cells.sort_values("max_rel_err", ascending=False).head(5)[["ex", "split", "sex", "band", "max_rel_err"]].to_dict("records"),
                 "pass": share >= 0.90}
    out["F2"] = {"note": "Report only. Four published percentiles (p25–p90) can't identify the tails below p25 or above p90, so the lognormal tails are an assumption."}
    x1 = {}
    for s in (1, 2):
        lo, hi = COVER[s]
        sub = gen[(gen.sex == s) & gen.age.between(lo, hi)]
        for l in sm.LIFTS:
            med = float(sub[f"e1RM_{l}"].median())
            ref = sp["marginals"]["lifts"][l][str(s)]["sex_median_kg"]
            r = med / ref
            x1[f"{s}|{l}"] = {"gen_median_kg": med, "gymstreak_sex_median_kg": ref, "ratio": r, "flag": not (0.8 <= r <= 1.25)}
    out["X1"] = {"cells": x1, "flagged": [k for k, v in x1.items() if v["flag"]],
                 "note": "Not expected to equal 1 (KNHANES vs GymStreak bodyweight and age mix). Flag if outside 0.8–1.25."}
    mono, tot = 0, 0
    for c in ["Barbell_Bench_Press", "Barbell_Squats", "Barbell_Deadlift"]:
        for sx in ("male", "female"):
            bw = cells[(cells.ex == c) & (cells.sex == sx) & (cells.split == "sex_x_bodyweight")].copy()
            bw["mid"] = bw.band.map(lambda b: sm.band_mid(b)[2])
            med = bw.sort_values("mid").quantiles_kg.map(lambda q: q["p50_kg"]).to_numpy()
            tot += max(0, len(med) - 1)
            mono += int(np.sum(np.diff(med) >= 0))
    out["X2"] = {"nondecreasing_pairs": mono, "pairs": tot, "share": mono / tot, "pass": mono / tot >= 0.90}
    d1 = {}
    for s in (1, 2):
        e = sp["dependence"]["by_sex"][str(s)]["eigenvalues"]
        d1[str(s)] = {"min_eigenvalue": min(e), "pd": min(e) > 0, "resid_corr": sp["dependence"]["by_sex"][str(s)]["resid_corr"]}
    out["D1"] = {"cells": d1, "pass": all(v["pd"] for v in d1.values()), "note": "athlete-derived (OpenPowerlifting raw SBD)"}
    vals = gen[[f"e1RM_{l}" for l in sm.LIFTS]].to_numpy()
    out["G1"] = {"pass": bool(np.isfinite(vals).all() and (vals > 0).all())}
    n = len(gen)
    out["G2"] = {"rejection_rate": meta["rejections"] / n, "pass": meta["rejections"] / n <= 0.005}
    ext = int(gen.strength_age_extrapolated.sum())
    exp = int(((gen.sex == 1) & (gen.age > 54)).sum() + ((gen.sex == 2) & (gen.age > 44)).sum())
    out["G3"] = {"age_extrapolated": ext, "expected": exp, "share": ext / n, "pass": ext == exp}
    return out


# ------------------------------------------------------------ HTML (inline SVG, no libraries)
def svg_hist(values, title, width=320, height=160, bins=30, color="#4C78A8", lines=()):
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    h, edges = np.histogram(v[(v >= lo) & (v <= hi)], bins=bins, range=(lo, hi))
    mx = h.max() or 1
    bw = (width - 40) / bins
    rects = "".join(f'<rect x="{30 + i * bw:.1f}" y="{height - 25 - (c / mx) * (height - 45):.1f}" width="{bw - 1:.1f}" '
                    f'height="{(c / mx) * (height - 45):.1f}" fill="{color}"/>' for i, c in enumerate(h))
    ls = ""
    for val, lab, col in lines:
        if lo <= val <= hi:
            x = 30 + (val - lo) / (hi - lo) * (width - 40)
            ls += (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="20" y2="{height - 25}" stroke="{col}" stroke-dasharray="3,2"/>'
                   f'<text x="{x + 2:.1f}" y="30" font-size="9" fill="{col}">{html.escape(lab)}</text>')
    ax = (f'<text x="30" y="{height - 8}" font-size="10">{lo:.0f}</text>'
          f'<text x="{width - 10}" y="{height - 8}" font-size="10" text-anchor="end">{hi:.0f} kg</text>')
    return (f'<svg width="{width}" height="{height}" role="img"><title>{html.escape(title)}</title>'
            f'<text x="30" y="14" font-size="11" font-weight="600">{html.escape(title)}</text>{rects}{ls}{ax}</svg>')


def svg_scatter(x, y, title, width=260, height=220, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(n, len(x)), replace=False)
    x, y = np.asarray(x)[idx], np.asarray(y)[idx]
    x0, x1, y0, y1 = np.percentile(x, 1), np.percentile(x, 99), np.percentile(y, 1), np.percentile(y, 99)
    pts = "".join(f'<circle cx="{30 + (a - x0) / (x1 - x0) * (width - 40):.1f}" cy="{height - 25 - (b - y0) / (y1 - y0) * (height - 45):.1f}" r="1.3" fill="#4C78A8" fill-opacity="0.35"/>'
                  for a, b in zip(x, y) if x0 <= a <= x1 and y0 <= b <= y1)
    return (f'<svg width="{width}" height="{height}"><text x="30" y="14" font-size="11" font-weight="600">{html.escape(title)}</text>{pts}'
            f'<text x="30" y="{height - 8}" font-size="10">{x0:.0f}–{x1:.0f}</text><text x="4" y="30" font-size="10">{y1:.0f}</text></svg>')


def write_html(path: Path, sp: dict, gen: pd.DataFrame, rep: dict, grip: dict | None):
    names = {"bench": "Bench press", "squat": "Back squat", "deadlift": "Deadlift"}
    sec = []
    for s, sl in ((1, "Men"), (2, "Women")):
        row = []
        for l in sm.LIFTS:
            q = next(c for c in sp["marginals"]["cells"] if c["ex"] == sm.LIFTS[l] and c["split"] == "sex"
                     and c["sex"] == ("male" if s == 1 else "female"))["quantiles_kg"]
            row.append(svg_hist(gen.loc[gen.sex == s, f"e1RM_{l}"], f"{sl} — {names[l]} (generated, KNHANES bodyweights)",
                                lines=((q["p50_kg"], "GymStreak p50", "#E45756"), (q["p90_kg"], "p90", "#F58518"))))
        sec.append(f"<h3>{sl}</h3><div class='row'>{''.join(row)}</div>")
        sec.append("<div class='row'>" + svg_scatter(gen.loc[gen.sex == s, "e1RM_squat"], gen.loc[gen.sex == s, "e1RM_deadlift"], f"{sl}: squat (x) vs deadlift (y)")
                   + svg_scatter(gen.loc[gen.sex == s, "e1RM_bench"], gen.loc[gen.sex == s, "e1RM_squat"], f"{sl}: bench (x) vs squat (y)")
                   + svg_scatter(gen.loc[gen.sex == s, "HE_wt"], gen.loc[gen.sex == s, "e1RM_bench"], f"{sl}: bodyweight (x) vs bench (y)") + "</div>")
    tab = "".join(f"<tr><td>{k}</td><td>{'PASS' if v.get('pass') else ('FAIL' if 'pass' in v else 'report')}</td>"
                  f"<td>{html.escape(json.dumps({kk: vv for kk, vv in v.items() if kk not in ('cells', 'worst', 'resid_corr')}, default=float)[:300])}</td></tr>"
                  for k, v in rep.items())
    by = []
    for s in (1, 2):
        for lo, hi in ((18, 29), (30, 39), (40, 49), (50, 64)):
            sub = gen[(gen.sex == s) & gen.age.between(lo, hi)]
            by.append(f"<tr><td>{'M' if s == 1 else 'F'} {lo}-{hi}</td>" + "".join(
                f"<td>{sub[f'e1RM_{l}'].quantile(.25):.0f} / {sub[f'e1RM_{l}'].median():.0f} / {sub[f'e1RM_{l}'].quantile(.9):.0f}</td>" for l in sm.LIFTS)
                + f"<td>{sub.strength_age_extrapolated.mean() * 100:.0f}%</td></tr>")
    g = ""
    if grip:
        g = "<h3>Korean anchor: KNHANES 2022 grip (max of trials, kg), mean by sex × age</h3><p>" + html.escape(
            ", ".join(f"{k}: {v.get('mean', float('nan')):.1f}" for k, v in grip.items() if isinstance(v, dict) and 'mean' in v)) + "</p>"
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>Strength model check</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1100px}} .row{{display:flex;flex-wrap:wrap;gap:8px}}
table{{border-collapse:collapse;font-size:12px}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}</style></head><body>
<h1>FG-P2-003 Task B: initial e1RM model (local only)</h1>
<p>Generated n={len(gen)}. Marginals: GymStreak app users (Epley 1–10 reps, CC BY 4.0). Dependence between lifts: OpenPowerlifting raw SBD athletes.
<b>The age effect is assumed additive; transfer to Korean adults is unverified.</b> Men 55–64 and women 45–64 are outside GymStreak's age coverage (age-extrapolated).</p>
<h2>Checks (docs/strength_validation_criteria.md)</h2><table><tr><th>ID</th><th>Result</th><th>Detail</th></tr>{tab}</table>
<h2>Generated e1RM p25 / p50 / p90 (kg) by sex × age</h2><table><tr><th>cell</th><th>bench</th><th>squat</th><th>deadlift</th><th>age-extrapolated</th></tr>{''.join(by)}</table>
<h2>Distributions</h2>{''.join(sec)}{g}</body></html>"""
    path.write_text(doc, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strength", type=Path, default=Path("results/strength_params.json"))
    ap.add_argument("--params", type=Path, default=Path("results/knhanes_model_params.json"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("results/strength_validation.json"))
    ap.add_argument("--html", type=Path, default=Path("results/strength_model_check.html"))
    a = ap.parse_args(argv)
    sp = json.loads(a.strength.read_text(encoding="utf-8"))
    params = json.loads(a.params.read_text(encoding="utf-8"))
    pop, _ = pg.generate(params, a.n, a.seed)
    gen, meta = sm.add_strength(pop, sp, a.seed + 7, a.lam)
    rep = checks(sp, gen, meta)
    sens = {}
    for lam in (1.0, 0.75, 0.5):
        g2, _ = sm.add_strength(pop.head(5000), sp, a.seed + 11, lam)
        for s in (1, 2):
            x = np.log(g2.loc[g2.sex == s, ["e1RM_bench", "e1RM_squat", "e1RM_deadlift"]])
            sens[f"lambda={lam}|sex={s}"] = np.corrcoef(x.T.to_numpy()).round(3).tolist()
    out = {"criteria": "docs/strength_validation_criteria.md", "n": a.n, "seed": a.seed, "meta": meta,
           "checks": rep, "sensitivity_generated_log_corr": sens,
           "summary": {k: ("PASS" if v.get("pass") else "FAIL") if "pass" in v else "report" for k, v in rep.items()}}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    grip = params.get("params", {}).get("grip", {}).get("2022", {}).get("cells")
    write_html(a.html, sp, gen, rep, grip)
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
