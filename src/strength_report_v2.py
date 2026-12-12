"""FitGraph research — FG-P2-003-1 Workstream A: validate strength model v2 against
docs/validation_003_1.md (section A). Outputs are local only (results/ is git-ignored).

Inputs: results/v003_1/strength_params_v2.json (public-data fit) and results/knhanes_model_params.json
(aggregate KNHANES parameters; only used to generate bodyweights and ages).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population_generator as pg  # noqa: E402
import strength_model_v2 as s2  # noqa: E402

DEV_SEED = 20261129
EVAL_SEEDS = [20261130, 20261131, 20261132, 20261133, 20261134]
QGEN = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
COVER = {1: (18, 54), 2: (18, 44)}


def relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b) / b


# ---------------------------------------------------------------- knot-level F1 (L0, L1)
def f1_knots(sp2: dict, sp_l0: dict) -> dict:
    out = {}
    cells = pd.DataFrame(sp_l0["marginals"]["cells"])
    out["L0"] = {"share_cells_le_5pct": float((cells.max_rel_err <= 0.05).mean()), "n_cells": int(len(cells)),
                 "pass": bool((cells.max_rel_err <= 0.05).mean() >= 0.90), "scope": "all published cells (003 definition)"}
    errs = []
    for l in s2.LIFTS:
        for s in (1, 2):
            for c in sp2["marginals"]["lifts"][l][str(s)]["bw_cells"]:
                errs.append(c["l1_max_rel_err"])
    errs = np.array(errs)
    out["L1"] = {"share_cells_le_5pct": float((errs <= 0.05).mean()), "n_cells": int(len(errs)),
                 "pass": bool((errs <= 0.05).mean() >= 0.90),
                 "scope": "sex x bodyweight cells (L1 is defined per bodyweight cell; per-cell lognormal)"}
    out["Q"] = {"status": "CONSTRUCTION", "note": "Q reproduces its own knots exactly by construction; not an independent check."}
    return out


# ---------------------------------------------------------------- F1-gen per bodyweight cell
def f1_gen(sp2: dict, model: str, lam: float, seed: int, n: int = 20000) -> dict:
    ss = np.random.SeedSequence(seed)
    rows = []
    k = 0
    for l in s2.LIFTS:
        for s in (1, 2):
            for c in sp2["marginals"]["lifts"][l][str(s)]["bw_cells"]:
                rng = np.random.default_rng(ss.spawn(1)[0])
                bw = rng.uniform(c["lo"], c["hi"], n)
                cols, meta = s2.draw(sp2, model, np.full(n, s), np.full(n, 30.0), bw, rng, lam, "AGE_ZERO")
                v = cols[f"latent_e1rm_{l}_kg"]
                q = np.quantile(v, s2.PCTS)
                pub = np.exp(c["logq"])
                e = relerr(q, pub)
                rows.append({"lift": l, "sex": s, "band": c["band"], "n_users": c["n_users"], "max_rel_err": float(e.max()),
                             "rel_err": dict(zip(["p25", "p50", "p75", "p90"], e.round(4).tolist())),
                             "rejection_rate": meta["rejection_rate_per_person"]})
                k += 1
    df = pd.DataFrame(rows)
    share = float((df.max_rel_err <= 0.05).mean())
    return {"share_cells_le_5pct": share, "n_cells": int(len(df)), "pass": share >= 0.90,
            "max_rel_err": float(df.max_rel_err.max()),
            "worst": df.sort_values("max_rel_err", ascending=False).head(6).to_dict("records"),
            "by_quantile_mean_rel_err": {p: float(np.mean([r[p] for r in df.rel_err])) for p in ["p25", "p50", "p75", "p90"]},
            "assumptions": "BW ~ Uniform[lo, hi+1) within the cell; age effect g = 0 (cells are marginal over app ages)"}


# ---------------------------------------------------------------- F1-LOO
def f1_loo(sp2: dict) -> dict:
    res = {}
    for model in ("L1", "Q"):
        rows, edge = [], []
        for l in s2.LIFTS:
            for s in (1, 2):
                cells = sp2["marginals"]["lifts"][l][str(s)]["bw_cells"]
                for i, c in enumerate(cells):
                    bw = np.array([c["mid"]])
                    knots, mu, sig, _ = s2._interp_cells(cells, bw, exclude=i)
                    pred = np.exp(mu[0] + sig[0] * s2.ZK) if model == "L1" else np.exp(knots[0])
                    e = relerr(pred, np.exp(c["logq"]))
                    r = {"lift": l, "sex": s, "band": c["band"], "n_users": c["n_users"], "max_rel_err": float(e.max()),
                         "mean_rel_err": float(e.mean()), **{f"err_{p}": float(x) for p, x in zip(["p25", "p50", "p75", "p90"], e)}}
                    (edge if i in (0, len(cells) - 1) else rows).append(r)
        df, de = pd.DataFrame(rows), pd.DataFrame(edge)
        res[model] = {"interior_cells": int(len(df)), "share_le_5pct": float((df.max_rel_err <= 0.05).mean()),
                      "share_le_10pct": float((df.max_rel_err <= 0.10).mean()),
                      "mean_rel_err_unweighted": float(df.mean_rel_err.mean()),
                      "mean_rel_err_nweighted": float(np.average(df.mean_rel_err, weights=df.n_users)),
                      "by_quantile": {p: float(df[f"err_{p}"].mean()) for p in ["p25", "p50", "p75", "p90"]},
                      "by_sex": {str(s): float(df[df.sex == s].mean_rel_err.mean()) for s in (1, 2)},
                      "by_lift": {l: float(df[df.lift == l].mean_rel_err.mean()) for l in s2.LIFTS},
                      "edge_cells_extrapolation": {"n": int(len(de)), "mean_rel_err": float(de.mean_rel_err.mean()),
                                                   "share_le_5pct": float((de.max_rel_err <= 0.05).mean())}}
    res["Q_clearly_worse_than_L1"] = res["Q"]["mean_rel_err_unweighted"] > 1.25 * res["L1"]["mean_rel_err_unweighted"]
    return res


# ---------------------------------------------------------------- X3 mixture vs sex-level
def x3_mixture(sp2: dict, model: str, lam: float, seed: int, per_user: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for l in s2.LIFTS:
        for s in (1, 2):
            cells = sp2["marginals"]["lifts"][l][str(s)]["bw_cells"]
            bw = np.concatenate([rng.uniform(c["lo"], c["hi"], c["n_users"] * per_user) for c in cells])
            cols, _ = s2.draw(sp2, model, np.full(len(bw), s), np.full(len(bw), 30.0), bw, rng, lam, "AGE_ZERO")
            q = np.quantile(cols[f"latent_e1rm_{l}_kg"], s2.PCTS)
            e = relerr(q, np.exp(sp2["marginals"]["lifts"][l][str(s)]["sex_logq"]))
            out[f"{s}|{l}"] = {"rel_err": dict(zip(["p25", "p50", "p75", "p90"], e.round(4).tolist())), "max": float(e.max())}
    return {"cells": out, "note": "Internal check only; the sex-level figures include users without a bodyweight."}


# ---------------------------------------------------------------- population-level checks
def pop_checks(sp2: dict, pop: pd.DataFrame, model: str, lam: float, age_scen: str, seed: int) -> tuple[pd.DataFrame, dict]:
    gen, meta = s2.add_strength_v2(pop, sp2, seed, model, lam, age_scen)
    r = {"meta": meta}
    vals = gen[[f"latent_e1rm_{l}_kg" for l in s2.LIFTS]].to_numpy()
    r["G1"] = {"pass": bool(np.isfinite(vals).all() and (vals > 0).all())}
    r["G2"] = {"rejection_rate_per_person": meta["rejection_rate_per_person"],
               "rejection_rate_per_proposal": meta["rejection_rate_per_proposal"],
               "by_lift_component": meta["rejections_by_lift_component"],
               "pass": meta["rejection_rate_per_person"] <= 0.005}
    exp = int(((gen.sex == 1) & ((gen.age > 54) | (gen.age < 18))).sum() + ((gen.sex == 2) & ((gen.age > 44) | (gen.age < 18))).sum())
    r["G3"] = {"age_extrapolated": int(gen.age_extrapolated.sum()), "expected": exp, "share": float(gen.age_extrapolated.mean()),
               "bw_extrapolated_share": {l: float(gen[f"bw_extrapolated_{l}"].mean()) for l in s2.LIFTS},
               "pass": int(gen.age_extrapolated.sum()) == exp}
    x1 = {}
    for s in (1, 2):
        lo, hi = COVER[s]
        sub = gen[(gen.sex == s) & gen.age.between(lo, hi)]
        for l in s2.LIFTS:
            med = float(sub[f"latent_e1rm_{l}_kg"].median())
            ref = float(np.exp(sp2["marginals"]["lifts"][l][str(s)]["sex_logq"][1]))
            x1[f"{s}|{l}"] = {"gen_median_kg": med, "gymstreak_sex_median_kg": ref, "ratio": med / ref,
                              "flag": not (0.8 <= med / ref <= 1.25)}
    r["X1"] = {"cells": x1, "flagged": [k for k, v in x1.items() if v["flag"]]}
    r["P1"] = {"observed_zero_kg": int(sum((gen[f"observed_e1rm_{l}_kg"] == 0).sum() for l in s2.LIFTS)),
               "participation_null_share": float(gen[[f"exercise_participation_{l}" for l in s2.LIFTS]].isna().all(axis=1).mean()),
               "n_out_equals_n_in": len(gen) == len(pop)}
    r["P1"]["pass"] = r["P1"]["observed_zero_kg"] == 0 and r["P1"]["n_out_equals_n_in"]
    return gen, r


def describe(gen: pd.DataFrame) -> dict:
    d = {}
    for s in (1, 2):
        for l in s2.LIFTS:
            v = gen.loc[gen.sex == s, f"latent_e1rm_{l}_kg"].to_numpy()
            d[f"{s}|{l}"] = {"mean": float(v.mean()), "sd": float(v.std()),
                             **{f"p{int(q * 100):02d}": float(np.quantile(v, q)) for q in QGEN}}
    return d


def log_corr(gen: pd.DataFrame) -> dict:
    return {str(s): np.corrcoef(np.log(gen.loc[gen.sex == s, [f"latent_e1rm_{l}_kg" for l in s2.LIFTS]].to_numpy()).T).round(3).tolist()
            for s in (1, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sp2", type=Path, default=Path("results/v003_1/strength_params_v2.json"))
    ap.add_argument("--l0", type=Path, default=Path("results/strength_params.json"))
    ap.add_argument("--params", type=Path, default=Path("results/knhanes_model_params.json"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", type=Path, default=Path("results/v003_1/strength_validation_v2.json"))
    a = ap.parse_args(argv)
    sp2 = json.loads(a.sp2.read_text(encoding="utf-8"))
    sp0 = json.loads(a.l0.read_text(encoding="utf-8"))
    params = json.loads(a.params.read_text(encoding="utf-8"))
    out: dict = {"plan": "docs/validation_003_1.md section A", "n": a.n, "dev_seed": DEV_SEED, "eval_seeds": EVAL_SEEDS,
                 "data_audit": {"gymstreak": sp2["marginals"]["audit"], "openpowerlifting": sp2["dependence"]["audit"]}}

    # ---- development stage (seed 20261129): candidate comparison
    dev = {"F1_knots": f1_knots(sp2, sp0), "F1_LOO": f1_loo(sp2), "F1_gen": {}, "X3": {}}
    for m in s2.MODELS:
        dev["F1_gen"][m] = f1_gen(sp2, m, 0.75, DEV_SEED)
        dev["X3"][m] = x3_mixture(sp2, m, 0.75, DEV_SEED)
    pop, _ = pg.generate(params, a.n, DEV_SEED)
    dev["population"], gens = {}, {}
    for m in s2.MODELS:
        gens[m], dev["population"][m] = pop_checks(sp2, pop, m, 0.75, "AGE_NEAREST", DEV_SEED + 7)
        dev["population"][m]["describe"] = describe(gens[m])
    out["development"] = dev

    # ---- main model decision (rule in the plan)
    fg = {m: dev["F1_gen"][m]["pass"] for m in s2.MODELS}
    if dev["F1_LOO"]["Q_clearly_worse_than_L1"]:
        main_model = "L1"
        why = "Q's leave-one-out error is > 1.25 x L1's"
    elif fg["Q_T1"]:
        main_model, why = "Q_T1", "Q (T1 tails) passes F1-gen and is not clearly worse than L1 in leave-one-out"
    elif fg["L1"]:
        main_model, why = "L1", "Q_T1 fails F1-gen, L1 passes"
    else:
        main_model, why = "Q_T1", "both fail F1-gen; failure kept and reported (Q kept as main by default)"
    out["main_model"] = {"model": main_model, "reason": why, "lambda": 0.75, "age_scenario": "AGE_NEAREST"}

    # ---- F2 tails, copula C1/C2, age scenarios on the dev population
    out["F2_tails"] = {m: {k: {q: v[q] for q in ("p05", "p10", "p95", "p99")} for k, v in dev["population"][m]["describe"].items()}
                       for m in s2.MODELS}
    out["F2_tails"]["note"] = "Values beyond p25-p90 are ASSUMPTIONS (no published data there)."
    lam_gen = {}
    for lam in (0.0, 0.5, 0.75, 1.0):
        lam_gen[lam], _ = s2.add_strength_v2(pop, sp2, DEV_SEED + 7, main_model, lam, "AGE_NEAREST")
    c1 = {}
    for s in (1, 2):
        for l in s2.LIFTS:
            col = f"latent_e1rm_{l}_kg"
            q0 = np.quantile(lam_gen[0.0].loc[lam_gen[0.0].sex == s, col], [.1, .25, .5, .75, .9])
            q1 = np.quantile(lam_gen[0.75].loc[lam_gen[0.75].sex == s, col], [.1, .25, .5, .75, .9])
            c1[f"{s}|{l}"] = float(relerr(q1, q0).max())
    out["C1"] = {"max_rel_diff_by_cell": c1, "pass": max(c1.values()) <= 0.03}
    out["C2"] = {f"lambda={k}": log_corr(v) for k, v in lam_gen.items()}
    out["C2"]["target_R_normal_score"] = {s: sp2["dependence"]["by_sex"][s]["R_normal_score"] for s in ("1", "2")}
    out["D1"] = {s: {"positive_definite": sp2["dependence"]["by_sex"][s]["positive_definite"],
                     "eigenvalues": sp2["dependence"]["by_sex"][s]["eigenvalues_R_normal_score"],
                     "R_normal_score": sp2["dependence"]["by_sex"][s]["R_normal_score"],
                     "R_pearson": sp2["dependence"]["by_sex"][s]["R_pearson_resid"],
                     "R_spearman": sp2["dependence"]["by_sex"][s]["R_spearman_resid"]} for s in ("1", "2")}
    out["D1"]["pass"] = all(out["D1"][s]["positive_definite"] for s in ("1", "2"))
    age = {}
    for sc in s2.AGE_SCEN:
        g, r = pop_checks(sp2, pop, main_model, 0.75, sc, DEV_SEED + 7)
        age[sc] = {"G2": r["G2"]["rejection_rate_per_person"], "by_sex_age": {}}
        for s in (1, 2):
            for lo, hi in ((18, 29), (30, 39), (40, 44), (45, 49), (50, 54), (55, 64)):
                sub = g[(g.sex == s) & g.age.between(lo, hi)]
                age[sc]["by_sex_age"][f"{s}|{lo}-{hi}"] = {l: float(sub[f"latent_e1rm_{l}_kg"].median()) for l in s2.LIFTS}
    out["age_scenarios"] = age
    out["age_scenarios"]["AGE_MARGINAL_CALIBRATED"] = "NOT_EVALUATED: app users' joint age x bodyweight composition is not published"

    # ---- final evaluation: 5 independent seeds, main model
    fin = []
    for sd in EVAL_SEEDS:
        p_s, _ = pg.generate(params, a.n, sd)
        g, r = pop_checks(sp2, p_s, main_model, 0.75, "AGE_NEAREST", sd + 7)
        fg_s = f1_gen(sp2, main_model, 0.75, sd, n=a.n)
        fin.append({"seed": sd, "F1_gen_share": fg_s["share_cells_le_5pct"], "F1_gen_pass": fg_s["pass"],
                    "G1": r["G1"]["pass"], "G2_per_person": r["G2"]["rejection_rate_per_person"],
                    "G2_per_proposal": r["G2"]["rejection_rate_per_proposal"], "G2_pass": r["G2"]["pass"],
                    "G3": r["G3"]["pass"], "P1": r["P1"]["pass"], "describe": describe(g)})
    def mc(key):
        v = np.array([f[key] for f in fin], float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "mc_se": float(v.std(ddof=1) / np.sqrt(len(v))),
                "min": float(v.min()), "max": float(v.max())}
    stab = {}
    for k in fin[0]["describe"]:
        for q in ("p05", "p50", "p95"):
            v = np.array([f["describe"][k][q] for f in fin])
            stab[f"{k}|{q}"] = {"mean": float(v.mean()), "mc_se": float(v.std(ddof=1) / np.sqrt(len(v)))}
    out["final_evaluation"] = {"per_seed": [{k: v for k, v in f.items() if k != "describe"} for f in fin],
                               "F1_gen_share": mc("F1_gen_share"), "G2_per_person": mc("G2_per_person"),
                               "G2_per_proposal": mc("G2_per_proposal"), "quantile_stability": stab,
                               "verdict": {"F1_gen": "PASS" if all(f["F1_gen_pass"] for f in fin) else "FAIL",
                                           "G1": "PASS" if all(f["G1"] for f in fin) else "FAIL",
                                           "G2": "PASS" if all(f["G2_pass"] for f in fin) else "FAIL",
                                           "G3": "PASS" if all(f["G3"] for f in fin) else "FAIL",
                                           "P1": "PASS" if all(f["P1"] for f in fin) else "FAIL"}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    # local generated sample for the dashboard (synthetic rows; local only)
    gens[main_model].to_csv(a.out.parent / "strength_v2_dev_sample.csv", index=False)
    print(json.dumps({"main_model": out["main_model"], "final": out["final_evaluation"]["verdict"],
                      "F1_gen_dev": {m: dev["F1_gen"][m]["share_cells_le_5pct"] for m in s2.MODELS},
                      "G2_dev": {m: dev["population"][m]["G2"]["rejection_rate_per_person"] for m in s2.MODELS},
                      "LOO": {m: dev["F1_LOO"][m]["mean_rel_err_unweighted"] for m in ("L1", "Q")},
                      "C1": out["C1"]["pass"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
