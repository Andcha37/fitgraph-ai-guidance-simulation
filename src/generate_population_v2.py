"""FitGraph research — FG-P2-003-1 Workstream D: integrated initial virtual-population generator.

generate_population_v2(params, strength_params, caffeine_params, smm_params, n, seed, scenario_config)
links: base population (population_generator.generate, unchanged) -> latent strength (strength_model_v2)
-> one day of caffeine (caffeine_v2.caffeine_day) -> SMM (smm_model; blocked until validated).
The order is a generation order, not a causal claim. Each module has its own RNG stream from
numpy SeedSequence.spawn, so adding or changing a module never changes the base population or the
other modules. Values the parameters don't provide are left null with a missing_reason; nothing is
estimated on the fly. Outputs built from real-data parameters are LOCAL ONLY.

Usage (local):
  python src/generate_population_v2.py --params results/knhanes_model_params.json \
      --strength results/v003_1/strength_params_v2.json --caffeine results/v003_1/caffeine_validation_v2.json \
      --n 20000 --seed 20261130 --out results/v003_1/virtual_population_v2.csv
  python src/generate_population_v2.py --demo --n 200 --out results/v003_1/demo_population_v2.csv   (synthetic fixture)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caffeine_v2 as c2  # noqa: E402
import nutrition_joint as nj  # noqa: E402
import strength_conditional_smm as cs  # noqa: E402
import population_generator as pg  # noqa: E402
import smm_model as smm  # noqa: E402
import strength_model_v2 as s2  # noqa: E402

GEN2_VERSION = "0.4.0"  # FG-P2-003-3: SMM-conditional strength, joint nutrition, sleep range flag
DEFAULT_SCENARIO = {"strength_model": "Q_T1", "lambda": 0.75, "age_scenario": "AGE_NEAREST",
                    "pbf_source": "primary_2022_wt_bia", "hw_source": "pooled_2022_2024", "with_nutrition": True,
                    "strength_dependence": "athlete", "smm_scenario": "P0", "caffeine_scenario": None,
                    "nutrition_model": "N1", "nutrition_resid": "emp",
                    "caffeine_time_unknown": "redraw"}   # R6-C F2: 'redraw' (valid bins, own stream) | 'keep' (earlier: hour None)
SLEEP_RANGE = (3.0, 14.0)  # flag only (h/day); the 003-2 normal draw is kept so the base population is unchanged
DEPENDENCE = {"athlete": 0.0, "body_rho_0.2": 0.2, "body_rho_0.4": 0.4}


def body_score(pop: pd.DataFrame, params: dict, pbf_source: str = "primary_2022_wt_bia") -> np.ndarray:
    """Normal score of the lean-mass residual given sex, age, height and weight: A = -(PBF - PBF_hat)/resid_sd."""
    p = params["params"] if "params" in params else params
    A = np.empty(len(pop))
    for s in (1, 2):
        m = (pop.sex == s).to_numpy()
        f = p["pbf"][pbf_source][str(s)]
        c = f["coef"]
        hat = c["const"] + sum(c[k] * pop.loc[m, {"age": "age", "HE_ht": "HE_ht", "HE_wt": "HE_wt"}[k]].to_numpy(float) for k in f["x"])
        A[m] = -(pop.loc[m, "BIA_PBF"].to_numpy(float) - hat) / f["resid_sd"]
    return A
BASE_COLS = ["pid", "sex", "age", "age10", "HE_ht", "HE_wt", "BIA_PBF", "FM", "FFM", "ALM", "BE5_1", "rt_days_label", "SLP_WEEK"]


def _sha(path: Path | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _child_int(ss: np.random.SeedSequence) -> int:
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def generate_population_v2(params: dict, strength_params: dict | None, caffeine_params: dict | None, smm_params: dict | None,
                           n: int, seed: int, scenario_config: dict | None = None, nutrition_params: dict | None = None,
                           smm_conditional: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """v0.4 order: base -> SMM (verified gate + provisional) -> strength (optionally SMM-conditional) -> caffeine ->
    nutrition. SeedSequence children keep their identity (0 base, 1 strength, 2 caffeine, 3 SMM, 4 nutrition), so
    reordering or adding modules never changes another module's draws."""
    sc = {**DEFAULT_SCENARIO, **(scenario_config or {})}
    ss_base, ss_str, ss_caf, ss_smm, ss_nut, ss_usual = np.random.SeedSequence(seed).spawn(6)   # child 5 (FG-P4-003) added last
    pop, base_meta = pg.generate(params, n, _child_int(ss_base), sc["pbf_source"], sc["hw_source"], sc["with_nutrition"])
    pop["pid"] = [f"v2-{seed}-{i:06d}" for i in range(n)]
    if "N_EN_singleday" in pop:
        pop["nutrition_scope"] = "single_day_draw (not usual intake)"
    slp = pop["SLP_WEEK"].to_numpy(float)
    pop["sleep_out_of_range"] = (slp < SLEEP_RANGE[0]) | (slp > SLEEP_RANGE[1])
    prov = {"generator": "generate_population_v2.py", "version": GEN2_VERSION, "seed": seed, "n": n, "scenario": sc,
            "rng_streams": "SeedSequence(seed).spawn(6): base, strength, caffeine, smm, nutrition, usual-composition", "base": base_meta,
            "sleep_out_of_range_share": float(pop["sleep_out_of_range"].mean()), "modules": {}}

    ss_smm_ver, ss_smm_prov = ss_smm.spawn(2)
    pop, m = smm.add_smm(pop, smm_params, ss_smm_ver)
    prov["modules"]["smm"] = m
    pop, m2 = smm.add_smm_provisional(pop, sc["smm_scenario"], ss_smm_prov)
    prov["modules"]["smm_provisional"] = m2

    dep = sc["strength_dependence"]
    if strength_params:
        if dep in cs.R_SCENARIOS:
            pop, m = cs.add_strength_smm(pop, strength_params, ss_str, smm_conditional, dep, sc["strength_model"], sc["lambda"], sc["age_scenario"])
            status = m["status"]
        else:
            rho = DEPENDENCE[dep]
            A = body_score(pop, params, sc["pbf_source"]) if rho else None
            pop, m = s2.add_strength_v2(pop, strength_params, ss_str, sc["strength_model"], sc["lambda"], sc["age_scenario"], rho=rho, body_score=A)
            status = "default (athlete copula)" if not rho else "SENSITIVITY: assumed body-strength correlation, not a Korean estimate"
        prov["modules"]["strength"] = {**m, "version": s2.SM2_VERSION, "dependence": dep, "dependence_status": status}
    else:
        for l in s2.LIFTS:
            pop[f"latent_e1rm_{l}_kg"] = np.nan
        pop["strength_missing_reason"] = "no strength parameters"
        prov["modules"]["strength"] = {"status": "NOT_GENERATED"}

    if caffeine_params:
        rng = np.random.default_rng(ss_caf)
        # R6-C F2: own stream for redrawing 'time_unknown' event hours (child of the caffeine stream; nothing else uses it)
        rng_time = np.random.default_rng(ss_caf.spawn(1)[0]) if sc["caffeine_time_unknown"] == "redraw" else None
        days = [c2.caffeine_day(caffeine_params, int(s), int(a), rng, rng_time) for s, a in zip(pop.sex, pop.age)]
        pop["caf_day_status"] = [d["caf_status"] for d in days]
        pop["caf_day_total_mg"] = [d["caf_total_mg"] for d in days]
        pop["caf_day_events"] = [json.dumps(d["caf_events"]) if d["caf_events"] is not None else None for d in days]
        pop["caf_missing_reason"] = [d["caf_missing_reason"] for d in days]
        prov["modules"]["caffeine"] = {"status": "GENERATED", "family": caffeine_params.get("family"),
                                       "time_unknown": sc["caffeine_time_unknown"] + (" (P*(h) = P(h)/(1 - P(unknown)), own stream; "
                                                       "assumes recording of the time is independent of the actual time)" if sc["caffeine_time_unknown"] == "redraw" else ""),
                                       "scope": "one observed-day draw; not habitual intake; dietary caffeine only"}
    else:
        pop["caf_day_status"] = "unknown"
        pop["caf_day_total_mg"] = np.nan
        pop["caf_day_events"] = None
        pop["caf_missing_reason"] = "no caffeine parameters (researcher run pending)"
        prov["modules"]["caffeine"] = {"status": "NOT_GENERATED"}

    if nutrition_params:
        if "N_EN_singleday" in pop:
            pop = pop.rename(columns={"N_EN_singleday": "N_EN_singleday_legacy_v0_3"})
        g = nj.generate(nutrition_params, pop.sex.to_numpy(), pop.age.to_numpy(float), pop.HE_wt.to_numpy(float),
                        np.random.default_rng(ss_nut), sc["nutrition_model"], sc["nutrition_resid"])
        for c in g.columns:
            pop[c] = g[c].round(2).to_numpy()
        pop["nutrition_scope"] = "single_day_draw (not usual intake); joint macronutrient model " + sc["nutrition_model"] + "/" + sc["nutrition_resid"]
        if sc["nutrition_model"] == "N1":
            import p3_005_params as pp
            vr = {k: (pp.VR_SEOUL[k]["energy"], *pp.vr_alr(k)) for k in ("M", "F")}
            u = nj.usual_composition(nutrition_params, g, pop.sex.to_numpy(), pop.age.to_numpy(float), pop.HE_wt.to_numpy(float),
                                     np.random.default_rng(ss_usual), vr)
            for c in u.columns:
                pop[c] = u[c].to_numpy()
            pop["N_usual_scope"] = "usual composition = conditional draw given the single day (VR: Seoul 2013 Table 3); energy level from energy balance"
        prov["modules"]["nutrition"] = {"status": "GENERATED", "version": nj.NJ_VERSION, "model": sc["nutrition_model"],
                                        "resid": sc["nutrition_resid"], "redraws": g.attrs.get("redraws", 0)}
    else:
        prov["modules"]["nutrition"] = {"status": "LEGACY_ENERGY_ONLY" if "N_EN_singleday" in pop else "NOT_GENERATED"}
    return pop, prov


def demo_params() -> tuple[dict, dict, dict]:
    """SYNTHETIC fixture (made-up numbers) so the pipeline runs without restricted data. Not a research result."""
    a5 = [(18, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59), (60, 64)]
    p = {"sex_age5": {"p": {f"{s}|{lo}-{hi}": 1 / 18 for s in (1, 2) for lo, hi in a5}},
         "hw": {"pooled_2022_2024": {}}, "pbf": {"primary_2022_wt_bia": {}}, "alm": {}, "be5": {}, "sleep": {}, "nutrition": {}}
    for s, (h, w) in ((1, (173, 74)), (2, (160, 58))):
        for b in pg.AGE10:
            p["hw"]["pooled_2022_2024"][f"{s}|{b}"] = {"mean": [h, float(np.log(w))], "cov": [[36, 0.4], [0.4, 0.025]]}
            p["be5"][f"{s}|{b}"] = {"p": {"2": .2, "3": .2, "4": .2, "5": .2, "6": .2}}
            p["sleep"][f"{s}|{b}"] = {"mean": 7.0, "sd": 1.0}
        p["pbf"]["primary_2022_wt_bia"][str(s)] = {"x": ["age", "HE_ht", "HE_wt"], "coef": {"const": 20, "age": 0.1, "HE_ht": -0.1, "HE_wt": 0.3}, "resid_sd": 4}
        p["alm"][str(s)] = {"x": ["age", "HE_ht", "BIA_FFM"], "coef": {"const": 0, "age": -0.01, "HE_ht": 0.0, "BIA_FFM": 0.42}, "resid_sd": 1}
        p["nutrition"][str(s)] = {"logEN": {"x": ["age", "HE_wt"], "coef": {"const": 7.5, "age": 0, "HE_wt": 0.002}, "resid_sd": 0.4}}
    cells = lambda f: [{"band": f"{lo}-{lo + 9} kg", "lo": lo, "hi": lo + 10, "mid": lo + 5, "n_users": 500,
                        "logq": np.log(np.array([50, 62, 78, 94]) * f * (1 + (lo - 70) / 300)).tolist(), "l1_mu": float(np.log(62 * f)),
                        "l1_sigma": 0.33, "l1_max_rel_err": 0.0} for lo in (50, 60, 70, 80, 90, 100)]
    sp = {"marginals": {"lifts": {l: {s: {"bw_cells": cells(k * (1 if s == "1" else 0.55)),
                                         "age_bands": [{"band": "18-34", "lo": 18, "hi": 34, "g": 0.0}, {"band": "35-54", "lo": 35, "hi": 54, "g": -0.02}],
                                         "sex_logq": []} for s in ("1", "2")} for l, k in (("bench", 1.0), ("squat", 1.2), ("deadlift", 1.35))}},
          "dependence": {"by_sex": {s: {"R_normal_score": [[1, .6, .55], [.6, 1, .75], [.55, .75, 1]]} for s in ("1", "2")}},
          "l0": {"marginals": {"lifts": {}}}}
    cp = {"family": "lognormal", "p_consumer": {f"{s}|{lo}-{hi}": 0.7 for s in (1, 2) for lo, hi in c2.AGE10},
          "amount_model": {"1": {"family": "lognormal", "mu": 4.6, "sigma": 0.9}, "2": {"family": "lognormal", "mu": 4.4, "sigma": 0.9}},
          "events": {"n_events_p": {"1": .5, "2": .35, "3": .15}, "event_hour_bin_p": {"06-09": .3, "09-12": .4, "12-15": .3},
                     "mean_ordered_share": {"1": [1.0], "2": [.6, .4], "3": [.5, .3, .2]}}}
    return p, sp, cp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path)
    ap.add_argument("--strength", type=Path)
    ap.add_argument("--caffeine", type=Path, help="caffeine validation JSON with scenarios.<label>.params")
    ap.add_argument("--caffeine-scenario", default="BREWED", help="scenario label inside the caffeine JSON (e.g. BREWED, UNIT_UNKNOWN, DOMESTIC_BREWED)")
    ap.add_argument("--smm-scenario", default="P0", choices=["none", *smm.SMM_SCENARIOS])
    ap.add_argument("--strength-dependence", default="athlete", choices=list(DEPENDENCE) + [k for k in cs.R_SCENARIOS if k != "B0"])
    ap.add_argument("--nutrition", type=Path, help="nutrition_joint.json (params) from the researcher-run fit")
    ap.add_argument("--nutrition-model", default="N1", choices=["N1", "N2"])
    ap.add_argument("--smm-conditional", type=Path, help="fitted SMM conditional model JSON (needed for B2_*)")
    ap.add_argument("--smm", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--scenario", type=str, default="{}", help="JSON overrides of the scenario config")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.demo:
        params, sp, cp = demo_params()
        sm_p = None
    else:
        params = json.loads(a.params.read_text(encoding="utf-8"))
        sp = json.loads(a.strength.read_text(encoding="utf-8")) if a.strength else None
        cp = None
        if a.caffeine and a.caffeine.exists():
            scs = json.loads(a.caffeine.read_text(encoding="utf-8"))["scenarios"]
            if a.caffeine_scenario not in scs:
                raise SystemExit(f"caffeine scenario {a.caffeine_scenario!r} not in {sorted(scs)}")
            cp = scs[a.caffeine_scenario].get("params")
            if cp is None:
                raise SystemExit(f"caffeine scenario {a.caffeine_scenario!r} has no fitted params")
        sm_p = json.loads(a.smm.read_text(encoding="utf-8")) if a.smm else None
    scen = {"smm_scenario": a.smm_scenario, "strength_dependence": a.strength_dependence,
            "caffeine_scenario": a.caffeine_scenario if cp else None, **json.loads(a.scenario)}
    nut = json.loads(a.nutrition.read_text(encoding="utf-8"))["params"] if (not a.demo and a.nutrition) else None
    cmod = json.loads(a.smm_conditional.read_text(encoding="utf-8")) if (not a.demo and a.smm_conditional) else None
    scen["nutrition_model"] = a.nutrition_model
    pop, prov = generate_population_v2(params, sp, cp, sm_p, a.n, a.seed, scen, nutrition_params=nut, smm_conditional=cmod)
    prov["inputs_sha256"] = {k: _sha(v) for k, v in (("params", a.params), ("strength", a.strength), ("caffeine", a.caffeine), ("smm", a.smm))}
    prov["synthetic_demo"] = bool(a.demo)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pop.to_csv(a.out, index=False, encoding="utf-8-sig")
    a.out.with_suffix(".provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {len(pop)} rows to {a.out} (+ provenance)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
