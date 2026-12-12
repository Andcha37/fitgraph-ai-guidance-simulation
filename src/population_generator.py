"""FitGraph research — FG-P2-002 Task D: prototype virtual-population generator.

The generator reads ONLY the aggregate parameter file written by
fitgraph_knhanes_model_fit.py. It never touches raw data and never resamples
real respondents. Every person is drawn from fitted probability models.

This is a BASELINE generator, not a finished human. It covers only the variables
the KNHANES data can identify: sex, age, height, weight, fat mass, fat-free
mass, body-fat %, appendicular lean mass, resistance-training days/week
category, and weekly sleep. Single-day nutrition is generated only as an
optional, clearly labelled draw. Strength/e1RM, training history, whole-body
SMM and caffeine are NOT generated yet (Task C).

Usage:
  python src/population_generator.py --params results/knhanes_model_params.json \
      --n 10000 --seed 20261129 --out results/virtual_population_seed20261129.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GEN_VERSION = "0.1.0"
AGE10 = ["18-29", "30-39", "40-49", "50-64"]

# Physical plausibility limits. Draws outside these bounds are REJECTED and
# redrawn, never clipped; the rejection rate is reported.
LIMITS = {"HE_ht": (130.0, 210.0), "HE_wt": (30.0, 200.0), "BIA_PBF": (3.0, 60.0)}


def a10_of(age: int) -> str:
    for lab in AGE10:
        lo, hi = map(int, lab.split("-"))
        if lo <= age <= hi:
            return lab
    raise ValueError(age)


def complete_probs(probs: dict) -> dict:
    """Fill suppressed categories. If exactly one level is suppressed (n<30), it gets
    the remainder 1 - sum(known shares), because the levels partition the cell.
    With two or more suppressed levels, the remainder is split evenly (assumption).
    This happens locally inside the generator only; the parameter file stays suppressed."""
    known = {k: float(v) for k, v in probs.items() if isinstance(v, (int, float))}
    missing = [k for k in probs if k not in known]
    if missing:
        rem = max(0.0, 1.0 - sum(known.values()))
        for k in missing:
            known[k] = rem / len(missing)
    return {k: known[k] for k in probs}


def _cat(rng, probs: dict) -> str:
    full = complete_probs(probs)
    keys = list(full)
    p = np.array([full[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _lin(fit: dict, x: dict) -> float:
    c = fit["coef"]
    return c["const"] + sum(c[k] * x[k] for k in fit["x"])


def generate(params: dict, n: int, seed: int, pbf_source: str = "primary_2022_wt_bia",
             hw_source: str = "pooled_2022_2024", with_nutrition: bool = False) -> tuple[pd.DataFrame, dict]:
    p = params["params"] if "params" in params else params
    rng = np.random.default_rng(seed)
    sa = {k: v for k, v in p["sex_age5"]["p"].items() if isinstance(v, (int, float))}
    if len(sa) != len(p["sex_age5"]["p"]):
        raise ValueError("sex x age5 cells are suppressed; cannot sample population shares")
    cells, probs = list(sa), np.array(list(sa.values()))
    rows, rejects = [], {"hw": 0, "pbf": 0}
    for i in range(n):
        s_str, band = cells[rng.choice(len(cells), p=probs / probs.sum())].split("|")
        sex = int(s_str)
        lo, hi = map(int, band.split("-"))
        age = int(rng.integers(lo, hi + 1))            # uniform within 5-year band (assumption)
        a10 = a10_of(age)
        hw = p["hw"][hw_source][f"{sex}|{a10}"]
        while True:
            h, lw = rng.multivariate_normal(hw["mean"], hw["cov"])
            w = float(np.exp(lw))
            if LIMITS["HE_ht"][0] <= h <= LIMITS["HE_ht"][1] and LIMITS["HE_wt"][0] <= w <= LIMITS["HE_wt"][1]:
                break
            rejects["hw"] += 1
        pf = p["pbf"][pbf_source][str(sex)]
        while True:
            pbf = _lin(pf, {"age": age, "HE_ht": h, "HE_wt": w}) + rng.normal(0, pf["resid_sd"])
            if LIMITS["BIA_PBF"][0] <= pbf <= LIMITS["BIA_PBF"][1]:
                break
            rejects["pbf"] += 1
        w = round(w, 1)                                  # report weight at survey precision first
        fm = round(w * pbf / 100.0, 2)
        ffm = round(w - fm, 2)                           # identity W = FM + FFM holds up to 0.01 rounding
        af = p["alm"][str(sex)]
        alm = _lin(af, {"age": age, "HE_ht": h, "BIA_FFM": ffm}) + rng.normal(0, af["resid_sd"])
        if alm > ffm:                                    # appendicular lean cannot exceed total FFM
            alm = ffm
            rejects["alm_capped"] = rejects.get("alm_capped", 0) + 1
        d = int(_cat(rng, p["be5"][f"{sex}|{a10}"]["p"]))
        sl = p["sleep"][f"{sex}|{a10}"]
        slp = float(rng.normal(sl["mean"], sl["sd"])) if "mean" in sl else np.nan
        row = {"pid": i, "sex": sex, "age": age, "age10": a10, "HE_ht": round(h, 1), "HE_wt": round(w, 1),
               "BIA_PBF": round(pbf, 2), "FM": round(fm, 2), "FFM": round(ffm, 2), "ALM": round(alm, 2),
               "BE5_1": d, "rt_days_label": {2: "1", 3: "2", 4: "3", 5: "4", 6: "5+"}[d],
               "SLP_WEEK": round(slp, 2)}
        if with_nutrition:
            nu = p["nutrition"][str(sex)]
            x = {"age": age, "HE_wt": w}
            row["N_EN_singleday"] = round(float(np.exp(_lin(nu["logEN"], x) + rng.normal(0, nu["logEN"]["resid_sd"]))), 0)
        rows.append(row)
    meta = {"generator": "population_generator.py", "version": GEN_VERSION, "seed": seed, "n": n,
            "pbf_source": pbf_source, "hw_source": hw_source, "rejections": {k: v for k, v in rejects.items() if k != "alm_capped"},
            "alm_capped": rejects.get("alm_capped", 0), "limits": LIMITS,
            "assumptions": [
                "Age is uniform within each 5-year band.",
                "(height, log weight) is bivariate normal within sex x 10-year band.",
                "Body-fat % is linear in age, height and weight within sex, with normal residuals.",
                "Appendicular lean mass is linear in age, height and FFM, with normal residuals, capped at FFM.",
                "BE5_1 code 6 = '5+ days'; exact 5/6/7 split not assigned.",
                "Sleep is normal per sex x 10-year band, independent of body given sex and age (not yet tested).",
                "Resistance-training category is independent of body given sex and age (see be5_body_assoc).",
            ],
            "not_generated": ["e1RM / strength", "training history and session logs", "whole-body SMM",
                              "caffeine", "usual nutrition intake", "within-person daily variation"]}
    return pd.DataFrame(rows), meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True, type=Path)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--pbf-source", default="primary_2022_wt_bia")
    ap.add_argument("--hw-source", default="pooled_2022_2024")
    ap.add_argument("--with-nutrition", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    params = json.loads(a.params.read_text(encoding="utf-8"))
    df, meta = generate(params, a.n, a.seed, a.pbf_source, a.hw_source, a.with_nutrition)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {a.n} virtual people (seed {a.seed}) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
