"""FitGraph research — FG-P2-002 Task D: validate generated populations against
the pre-specified criteria in docs/validation_criteria.md.

Inputs are aggregate files only: results/knhanes_audit.json and
results/knhanes_model_params.json. Raw data is never read.

Usage:
  python src/validate_population.py --params results/knhanes_model_params.json \
      --audit results/knhanes_audit.json --n 20000 --seed 20261129 --out results/population_validation.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population_generator as pg  # noqa: E402

AGE10 = pg.AGE10


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _z(gen, target, se_t, mc_se):
    se = math.sqrt((se_t or 0) ** 2 + mc_se ** 2)
    return (gen - target) / se if se > 0 else float("inf")


def reproduction(gen: pd.DataFrame, params: dict, audit: dict) -> dict:
    p = params["params"]
    out = {}
    n = len(gen)
    # R1
    t, se = p["male_share"]["p"], p["male_share"]["se"] or 0
    g = float((gen.sex == 1).mean())
    mc = math.sqrt(g * (1 - g) / n)
    out["R1"] = {"gen": g, "target": t, "pass": abs(g - t) <= 2 * se + 3 * mc}
    # R2
    cells = {}
    key = gen.sex.astype(str) + "|" + pd.cut(gen.age, [17, 24, 29, 34, 39, 44, 49, 54, 59, 64],
                                             labels=[f"{a}-{b}" for a, b in pg_age5()]).astype(str)
    for k, t in p["sex_age5"]["p"].items():
        if not _num(t):
            continue
        g = float((key == k).mean())
        se = p["sex_age5"]["se"].get(k) or 0
        mc = math.sqrt(max(g * (1 - g), 1e-12) / n)
        cells[k] = {"gen": g, "target": t, "pass": abs(g - t) <= 2 * se + 3 * mc}
    out["R2"] = {"cells": cells, "pass": all(c["pass"] for c in cells.values())}
    # R3
    st = audit["pooled"]["domains"]["anthropometry"]["by_stratum"]
    r3 = {}
    for s in (1, 2):
        for a in AGE10:
            tgt = st.get(f"sex={s}|age={a}", {}).get("variables", {})
            sub = gen[(gen.sex == s) & (gen.age10 == a)]
            for v in ("HE_ht", "HE_wt"):
                tv = tgt.get(v, {})
                if "weighted_mean" not in tv or len(sub) < 2:
                    continue
                mc = sub[v].std() / math.sqrt(len(sub))
                z = _z(sub[v].mean(), tv["weighted_mean"], tv["se_linearization"], mc)
                r3[f"{s}|{a}|{v}"] = {"gen": float(sub[v].mean()), "target": tv["weighted_mean"], "z": z, "pass": abs(z) < 3}
    out["R3"] = {"cells": r3, "pass": all(c["pass"] for c in r3.values())}
    # R4
    r4 = {}
    for cell, d in p["be5"].items():
        s, a = cell.split("|")
        sub = gen[(gen.sex == int(s)) & (gen.age10 == a)]
        for lv, t in d["p"].items():
            if not _num(t) or len(sub) == 0:
                continue
            g = float((sub.BE5_1 == int(lv)).mean())
            tol = 3 * math.sqrt(t * (1 - t) / len(sub)) + 0.01
            r4[f"{cell}|{lv}"] = {"gen": g, "target": t, "pass": abs(g - t) <= tol}
    out["R4"] = {"cells": r4, "pass": all(c["pass"] for c in r4.values())}
    # R5
    r5 = {}
    for s in (1, 2):
        c = audit["pooled"]["domains"]["anthropometry"]["by_stratum"][f"sex={s}"].get("weighted_correlation_complete_cases", {})
        if "matrix" in c:
            t = c["matrix"]["HE_ht"]["HE_wt"]
            sub = gen[gen.sex == s]
            g = float(np.corrcoef(sub.HE_ht, sub.HE_wt)[0, 1])
            r5[str(s)] = {"gen": g, "target": t, "pass": abs(g - t) <= 0.05}
    out["R5"] = {"cells": r5, "pass": all(c["pass"] for c in r5.values())}
    # R6
    r6 = {}
    bc = audit["years"]["2022"]["domains"]["body_composition"]["by_stratum"]
    for s in (1, 2):
        tv = bc[f"sex={s}"]["variables"].get("BIA_PBF", {})
        if "weighted_mean" in tv:
            sub = gen[gen.sex == s]
            z = _z(sub.BIA_PBF.mean(), tv["weighted_mean"], tv["se_linearization"], sub.BIA_PBF.std() / math.sqrt(len(sub)))
            r6[str(s)] = {"gen": float(sub.BIA_PBF.mean()), "target": tv["weighted_mean"], "z": z, "pass": abs(z) < 3}
    out["R6"] = {"cells": r6, "pass": all(c["pass"] for c in r6.values())}
    return out


def pg_age5():
    return [(18, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59), (60, 64)]


def heldout(params: dict, audit: dict, n: int, seed: int) -> dict:
    out = {}
    gen, _ = pg.generate(params, n, seed + 1, hw_source="fit_2022_2023")
    st = audit["years"]["2024"]["domains"]["anthropometry"]["by_stratum"]
    h1, h2 = {}, {}
    for s in (1, 2):
        for a in AGE10:
            tgt = st.get(f"sex={s}|age={a}", {}).get("variables", {})
            sub = gen[(gen.sex == s) & (gen.age10 == a)]
            for v in ("HE_ht", "HE_wt"):
                tv = tgt.get(v, {})
                if "weighted_mean" in tv and len(sub) > 1:
                    z = _z(sub[v].mean(), tv["weighted_mean"], tv["se_linearization"], sub[v].std() / math.sqrt(len(sub)))
                    h1[f"{s}|{a}|{v}"] = {"gen": float(sub[v].mean()), "target": tv["weighted_mean"], "z": z}
        tw = st[f"sex={s}"]["variables"].get("HE_wt", {}).get("weighted_quantiles", {})
        gw = gen[gen.sex == s].HE_wt
        if tw:
            h2[str(s)] = {q: {"gen": float(gw.quantile(int(q[1:]) / 100)), "target": tw[q],
                              "pass": abs(float(gw.quantile(int(q[1:]) / 100)) - tw[q]) <= (2 if q == "p50" else 4)}
                          for q in ("p5", "p50", "p95")}
    zs = [abs(c["z"]) for c in h1.values()]
    out["H1"] = {"cells": h1, "share_abs_z_lt2": float(np.mean([z < 2 for z in zs])) if zs else None,
                 "max_abs_z": max(zs) if zs else None,
                 "pass": bool(bool(zs) and np.mean([z < 2 for z in zs]) >= 0.75 and max(zs) <= 4)}
    out["H2"] = {"cells": h2, "pass": all(c["pass"] for d in h2.values() for c in d.values())}
    gen2, _ = pg.generate(params, n, seed + 2)
    h3 = {}
    bc23 = audit["years"]["2023"]["domains"]["body_composition"]["by_stratum"]
    for s in (1, 2):
        for a in AGE10:
            tv = bc23.get(f"sex={s}|age={a}", {}).get("variables", {}).get("BIA_PBF", {})
            sub = gen2[(gen2.sex == s) & (gen2.age10 == a)]
            if "weighted_mean" in tv and len(sub) > 1:
                z = _z(sub.BIA_PBF.mean(), tv["weighted_mean"], tv["se_linearization"], sub.BIA_PBF.std() / math.sqrt(len(sub)))
                h3[f"{s}|{a}"] = {"gen": float(sub.BIA_PBF.mean()), "target": tv["weighted_mean"], "z": z}
    zs3 = [abs(c["z"]) for c in h3.values()]
    out["H3"] = {"cells": h3, "share_abs_z_lt2": float(np.mean([z < 2 for z in zs3])) if zs3 else None,
                 "pass": bool(bool(zs3) and np.mean([z < 2 for z in zs3]) >= 0.75),
                 "note": "2023 BIA weight (wt_itvex) is provisional."}
    h4 = {}
    bc24 = audit["years"]["2024"]["domains"]["body_composition"]["by_stratum"]
    for s in (1, 2):
        tv = bc24.get(f"sex={s}", {}).get("variables", {}).get("BIA_PBF", {})
        sub = gen2[(gen2.sex == s) & gen2.age.between(40, 64)]
        if "weighted_mean" in tv and len(sub) > 1:
            z = _z(sub.BIA_PBF.mean(), tv["weighted_mean"], tv["se_linearization"], sub.BIA_PBF.std() / math.sqrt(len(sub)))
            h4[str(s)] = {"gen": float(sub.BIA_PBF.mean()), "target": tv["weighted_mean"], "z": z, "pass": abs(z) < 2}
    out["H4"] = {"cells": h4, "pass": all(c["pass"] for c in h4.values()), "note": "2024 BIA weight provisional; 40–64 only."}
    return out


def constraints(gen: pd.DataFrame, meta: dict) -> dict:
    err = (gen.FM + gen.FFM - gen.HE_wt).abs().max()
    n = len(gen)
    return {"C1": {"max_abs_error_kg": float(err), "pass": bool(err < 0.05)},
            "C2": {"alm_le_ffm_share": float((gen.ALM <= gen.FFM + 1e-9).mean()),
                   "pass": bool((gen.ALM <= gen.FFM + 1e-9).all())},
            "C3": {"reject_rate_hw": meta["rejections"]["hw"] / n, "reject_rate_pbf": meta["rejections"]["pbf"] / n,
                   "pass": meta["rejections"]["hw"] / n < 0.01 and meta["rejections"]["pbf"] / n < 0.01},
            "C4": {"pass": bool(gen.BIA_PBF.between(3, 60).all() and gen.HE_ht.between(130, 210).all()
                                and gen.HE_wt.between(30, 200).all())}}


# Expected number of evaluable cells per check (docs/validation_criteria.md). A check whose
# target cells are missing or suppressed reports those cells as NOT EVALUATED and never
# passes them automatically.
EXPECTED = {"reproduction.R1": 1, "reproduction.R2": 18, "reproduction.R3": 16, "reproduction.R4": 40,
            "reproduction.R5": 2, "reproduction.R6": 2, "heldout.H1": 16, "heldout.H2": 6,
            "heldout.H3": 8, "heldout.H4": 2, "heldout.H4_full": 2}
HOLDOUT_SCOPE = {
    "heldout.H1": "FULL holdout: (H, logW) fitted on 2022–2023 only, compared with 2024.",
    "heldout.H2": "FULL holdout: as H1.",
    "heldout.H3": "PARTIAL holdout: the PBF model uses 2022 only, but its (H, W) inputs come from the 2022–2024 pooled fit, which includes 2023.",
    "heldout.H4": "PARTIAL holdout: the PBF model uses 2022 only, but its (H, W) inputs come from the 2022–2024 pooled fit, which includes 2024.",
    "heldout.H4_full": "FULL holdout (added 2026-11-29 under FG-P2-003, before running): (H, W) from the 2022–2023 fit and PBF from 2022, compared with 2024 ages 40–64; pass if |z| < 2.",
}



def heldout_full(params: dict, audit: dict, n: int, seed: int) -> dict:
    gen, _ = pg.generate(params, n, seed + 3, hw_source="fit_2022_2023")
    bc24 = audit["years"]["2024"]["domains"]["body_composition"]["by_stratum"]
    cells = {}
    for s in (1, 2):
        tv = bc24.get(f"sex={s}", {}).get("variables", {}).get("BIA_PBF", {})
        sub = gen[(gen.sex == s) & gen.age.between(40, 64)]
        if "weighted_mean" in tv and len(sub) > 1:
            z = _z(sub.BIA_PBF.mean(), tv["weighted_mean"], tv["se_linearization"], sub.BIA_PBF.std() / math.sqrt(len(sub)))
            cells[str(s)] = {"gen": float(sub.BIA_PBF.mean()), "target": tv["weighted_mean"], "z": z, "pass": abs(z) < 2}
    return {"cells": cells, "pass": bool(cells) and all(c["pass"] for c in cells.values())}


def generator_diagnostics(gen: pd.DataFrame, meta: dict, params: dict) -> dict:
    """Report-only diagnostics requested in FG-P2-003 Task D (no pass/fail)."""
    p = params["params"]
    filled = {cell: [k for k, v in d["p"].items() if not _num(v)] for cell, d in p["be5"].items()}
    return {"alm_capped_at_ffm": int(meta.get("alm_capped", 0)),
            "alm_nonpositive": int((gen.ALM <= 0).sum()),
            "sleep_below_4h": int((gen.SLP_WEEK < 4).sum()), "sleep_above_11h": int((gen.SLP_WEEK > 11).sum()),
            "sleep_range": [float(gen.SLP_WEEK.min()), float(gen.SLP_WEEK.max())],
            "suppressed_be5_levels_filled": {k: v for k, v in filled.items() if v},
            "suppressed_fill_rule": "one suppressed level = remainder; two or more = equal split (assumption)",
            "weight_tails_note": "H2 compares p5/p95 with the 2024 data"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    params = json.loads(a.params.read_text(encoding="utf-8"))
    audit = json.loads(a.audit.read_text(encoding="utf-8"))
    gen, meta = pg.generate(params, a.n, a.seed)
    rep = {"criteria": "docs/validation_criteria.md", "n": a.n, "seed": a.seed, "generator_meta": meta,
           "reproduction": reproduction(gen, params, audit), "heldout": heldout(params, audit, a.n, a.seed),
           "constraints": constraints(gen, meta), "diagnostics": generator_diagnostics(gen, meta, params)}
    rep["heldout"]["H4_full"] = heldout_full(params, audit, a.n, a.seed)
    summary, counts = {}, {}
    for grp in ("reproduction", "heldout", "constraints"):
        for k, v in rep[grp].items():
            key = f"{grp}.{k}"
            if key in EXPECTED:
                cells = v.get("cells")
                if isinstance(cells, dict) and cells and all("gen" not in x for x in cells.values() if isinstance(x, dict)) and k == "H2":
                    got = sum(len(x) for x in cells.values())
                elif isinstance(cells, dict):
                    got = len(cells)
                else:
                    got = 1
                ne = max(0, EXPECTED[key] - got)
                counts[key] = {"expected": EXPECTED[key], "evaluated": got, "not_evaluated": ne}
                status = "PASS" if v.get("pass") else "FAIL"
                summary[key] = status if ne == 0 else f"{status} ({got}/{EXPECTED[key]} evaluated, {ne} NOT EVALUATED)"
            else:
                summary[key] = "PASS" if v.get("pass") else "FAIL"
            if key in HOLDOUT_SCOPE:
                v["scope"] = HOLDOUT_SCOPE[key]
    rep["evaluation_counts"] = counts
    rep["summary"] = summary
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(rep["summary"], indent=1, default=bool))
    return 0


if __name__ == "__main__":
    sys.exit(main())
