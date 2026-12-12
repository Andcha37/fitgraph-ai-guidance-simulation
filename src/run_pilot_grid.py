"""FG-P5-002 offline pilot grid: 10 independent artificial pairs x scenarios (engineering pilot, mock Analytics/Guidance).

Output: results/<outname>/<tag>/ (local). Every scenario is reported separately; no probability weights between scenarios.
Events are stored for EVERY run (P5); every row carries run_id / scenario_id / pid / world / sources / schema (P6).

Runs: 6 behaviour scenarios x tau_M (8/26/52) = 18, plus 13 core sensitivities (the FG-P5-001a slots, re-stated for
the FG-P3-005 parameters) = 31 (pre-registered), plus 7 additional FG-P3-005 sensitivities reported separately.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import pilot_engine as pe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grid():
    runs = []
    for beh in ("null", "low", "mid", "high", "habituation", "inappropriate"):
        for tau in (8.0, 26.0, 52.0):
            runs.append((f"beh-{beh}_tau{int(tau)}", pe.PhysioConfig(tau_M=tau), beh, {}, "core"))
    base = dict(tau_M=26.0)
    core = {   # tag: (physio overrides, behaviour overrides)
        "struct-latella_kg_c1": (dict(strength_structure="latella_kg_c1"), {}),
        "map-rank_cond": (dict(mapping="rank_cond"), {}),           # FG-P5-001a baseline, now a sensitivity (D2)
        "map-raw_cond": (dict(mapping="raw_cond"), {}),
        "Vref-3": (dict(V_ref=3.0), {}),
        "Vref-12": (dict(V_ref=12.0), {}),
        "H0-minimal": (dict(tau_M=None), {}),
        "pal-fixed-1.4": (dict(pal_total=1.4), {}),
        "pal-fixed-1.7": (dict(pal_total=1.7), {}),
        "ecf-0.5": (dict(ecf_err_scale=0.5), {}),
        "ecf-2.0": (dict(ecf_err_scale=2.0), {}),
        "met-replaced-1.5": ({}, dict(met_replaced=1.5)),
        "met-vigorous-02050": ({}, dict(met_vigorous=True)),
        "energy-imbalance-300kcal": (dict(energy_start="imbalance", dEI=-300 * 4.184), {}),
    }
    extra = {
        "kM-legacy-integralH": (dict(k_M_source="integral_H"), {}),
        "bia-test_only": (dict(bia="test_only"), {}),
        "decay-off": ({}, dict(decay=False)),
        "logprob-0.95": ({}, dict(log_prob=0.95)),
        "caffeine-threshold100": ({}, dict(caffeine_sleep_mode="threshold100")),
        "sleep-penalty-0.10": ({}, dict(sleep_short_penalty=0.10)),
        "intake-legacy": ({}, dict(intake_sd_source="legacy")),
    }
    for group, d in (("core", core), ("extra", extra)):
        for tag, (po, bo) in d.items():
            runs.append((f"sens-{tag}", pe.PhysioConfig(**{**base, **po}), "mid", bo, group))
    return runs


def grid_p5_003():
    """FG-P5-003 (docs/validation_p3_006_prereg.md 3e): prior vs new, only-on, leave-one-out and path scenarios."""
    from dataclasses import replace
    import p3_006_paths as px
    po, bo = pe.prior_configs()
    OFF, NEW = px.PathConfig.off(), px.PathConfig()
    runs = [("prior-mid_tau26", pe.PhysioConfig(tau_M=26.0, **po), "mid", bo, "prior"),
            ("prior-null_tau26", pe.PhysioConfig(tau_M=26.0, **po), "null", bo, "prior"),
            ("fix14_3-mid_tau26", pe.PhysioConfig(tau_M=26.0, paths=OFF), "mid", {}, "fix14_3")]
    for tau in (8.0, 26.0, 52.0):
        runs.append((f"new-mid_tau{int(tau)}", pe.PhysioConfig(tau_M=tau), "mid", {}, "new"))
    for beh in ("null", "low", "high", "inappropriate"):
        runs.append((f"new-{beh}_tau26", pe.PhysioConfig(tau_M=26.0), beh, {}, "new"))
    only = dict(E1=dict(E1="region"), E2s=dict(E2_amp=0.25), E3s=dict(E3="saner_upper"), E4=dict(E4_ei="tasali_sym", E4_partition=True),
                E5=dict(E5="on"), E6=dict(E6=True), E7=dict(E7=True), E8=dict(E8_a=2.0 / 3.0))
    for k, v in only.items():
        runs.append((f"only-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(OFF, **v)), "mid", {}, "only"))
    loo = dict(E1=dict(E1="off"), E4=dict(E4_ei="off", E4_partition=False), E5=dict(E5="off"), E6=dict(E6=False), E7=dict(E7=False), E8=dict(E8_a=0.0))
    for k, v in loo.items():
        runs.append((f"loo-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(NEW, **v)), "mid", {}, "loo"))
    scen = {"E1-pooled": (dict(E1="pooled"), {}, {}), "E1-pm": (dict(E1="pm"), {}, {}), "E2-plus0.25": (dict(E2_amp=0.25), {}, {}),
            "E2-minus0.25": (dict(E2_amp=-0.25), {}, {}), "E3-saner": (dict(E3="saner_upper"), {}, {}), "E4-ext": (dict(E4_ei="tasali_ext"), {}, {}),
            "E5-deadlift": (dict(E5="deadlift_transfer"), {}, {}), "E8-a1": (dict(E8_a=1.0), {}, {}),
            "decay-nofloor-habitual": ({}, {}, dict(decay_floor="untrained_only")), "pal-kim2017": ({}, dict(pal_source="kim2017"), {}),
            "caffeine-linear": ({}, {}, dict(caffeine_sleep_mode="linear")), "met-older-off": ({}, {}, dict(met_older=False))}
    for k, (pv, cv, bv_) in scen.items():
        runs.append((f"scen-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(NEW, **pv), **cv), "mid", bv_, "scenario"))
    return runs


def grid_p5_004(sample: str = "main"):
    """FG-P5-004 (docs/validation_p3_007_prereg.md section 3): R1', new reference, only-on, leave-one-out, scenarios.
    sample='s2' is the separate synthetic sample (V12: seed 20261208)."""
    from dataclasses import replace
    import p3_006_paths as px
    po3, bo3 = pe.p5_003_configs()
    po4, bo4 = pe.p5_004_configs()
    P53, P54 = po3["paths"], po4["paths"]
    c7 = px.load_calibration7()

    def ref_beh(beh):
        return bv.scaled_effective(beh, bo4) if beh in ("low", "high") else dict(bo4)
    if sample == "s2":
        return [("p5003-mid_tau26", pe.PhysioConfig(tau_M=26.0, paths=P53), "mid", bo3, "r1"),
                ("ref-mid_tau26", pe.PhysioConfig(tau_M=26.0, paths=P54), "mid", ref_beh("mid"), "ref"),
                ("ref-null_tau26", pe.PhysioConfig(tau_M=26.0, paths=P54), "null", ref_beh("null"), "ref"),
                ("ref-high_tau26", pe.PhysioConfig(tau_M=26.0, paths=P54), "high", ref_beh("high"), "ref")]
    runs = [("p5003-mid_tau26", pe.PhysioConfig(tau_M=26.0, paths=P53), "mid", bo3, "r1"),
            ("p5003-null_tau26", pe.PhysioConfig(tau_M=26.0, paths=P53), "null", bo3, "r1")]
    for beh in ("null", "low", "mid", "high", "inappropriate"):
        runs.append((f"ref-{beh}_tau26", pe.PhysioConfig(tau_M=26.0, paths=P54), beh, ref_beh(beh), "ref"))
    for tau in (8.0, 52.0, float(c7["P1_scenario"]["tau_M"])):
        runs.append((f"ref-mid_tau{tau:g}", pe.PhysioConfig(tau_M=tau, paths=P54), "mid", ref_beh("mid"), "tau"))
    # elements: (physio path overrides, behaviour overrides) that turn the element ON relative to FG-P5-003
    el = {"E8a": (dict(E8_a=P54.E8_a), {}), "E4b": (dict(E4b_xi="p3_007"), {}), "E5dl": (dict(E5="deadlift_ferreira"), {}),
          "E7rir": (dict(E7_rir=True), {}), "E2liao": (dict(E2_liao=P54.E2_liao), {}),
          "kernel": ({}, dict(kernel_mode="effective", J_eff_domain=bo4["J_eff_domain"])),
          "habit": ({}, dict(habituation=bo4["habituation"], habituation_scope="domain")),
          "carry": ({}, dict(carry_rho=bo4["carry_rho"])), "psiA": ({}, dict(psi_A=bo4["psi_A"])),
          "logging": ({}, dict(log_dropout_scale_wk=bo4["log_dropout_scale_wk"], log_dropout_shape=bo4["log_dropout_shape"]))}
    off = {"E8a": dict(E8_a=P53.E8_a), "E4b": dict(E4b_xi="p3_006"), "E5dl": dict(E5=P53.E5), "E7rir": dict(E7_rir=False),
           "E2liao": dict(E2_liao=0.0)}
    boff = {"kernel": dict(kernel_mode="decomposed", J_eff_domain=()), "habit": dict(habituation=0.0, habituation_scope="all"),
            "carry": dict(carry_rho=0.0), "psiA": dict(psi_A=bv.BehaviourParamsV2().psi_A), "logging": dict(log_dropout_scale_wk=0.0)}
    for k, (pv, bvv) in el.items():
        runs.append((f"only-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(P53, **pv)), "mid", dict(bo3, **bvv), "only"))
    for k in el:
        pv = off.get(k, {})
        runs.append((f"loo-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(P54, **pv)), "mid", dict(ref_beh("mid"), **boff.get(k, {})), "loo"))
    lo, hi = c7["P2_E8"]["a_interval"]
    b5 = json.load(open(bv.BEH7_FILE))["B5_logging"]["scale_weeks"]
    psi_lo, psi_hi = json.load(open(bv.BEH7_FILE))["B4_psiA"]["psi_A_interval"]
    scen = {"Mref-habitual": (dict(E8_mref="habitual"), {}), "Mref-a0": (dict(E8_a=0.0), {}),
            "E8-a23": (dict(E8_a=2.0 / 3.0), {}), "E8-aupper": (dict(E8_a=hi), {}), "E8-alower": (dict(E8_a=lo), {}),
            "E2-liao-upper": (dict(E2_liao=-0.24), {}), "E2-leota-plus0.25": (dict(E2_amp=0.25), {}),
            "E3-saner": (dict(E3="saner_upper"), {}), "E5-dl0": (dict(E5="on"), {}), "E4b-p3_006": (dict(E4b_xi="p3_006"), {}),
            "logging-complete": ({}, dict(log_dropout_scale_wk=0.0)), "logging-beginner": ({}, dict(log_dropout_scale_wk=b5["beginner"])),
            "logging-advanced": ({}, dict(log_dropout_scale_wk=b5["advanced"])),
            "psiA-lower": ({}, dict(psi_A=psi_lo)), "psiA-upper": ({}, dict(psi_A=psi_hi)),
            "habit-all-domains": ({}, dict(habituation_scope="all")), "habit-time-linear": ({}, dict(habituation_scope="time_linear")),
            "kernel-decomposed": ({}, dict(kernel_mode="decomposed", J_eff_domain=())), "carry-0": ({}, dict(carry_rho=0.0))}
    for k, (pv, bvv) in scen.items():
        runs.append((f"scen-{k}", pe.PhysioConfig(tau_M=26.0, paths=replace(P54, **pv)), "mid", dict(ref_beh("mid"), **bvv), "scenario"))
    return runs


def _one(args):
    pop, tag, cfg, beh, bover, seed, outdir = args
    tables, meta = pe.run_pilot(pop, cfg, bv.params_for(beh, **bover), seed, tag, outdir, keep_events=True)
    return tag, meta["seconds"]


def main_p5_004(sample: str = "main", workers: int = 6) -> int:
    from concurrent.futures import ProcessPoolExecutor
    seed, outname = (20261207, "p5_004") if sample == "main" else (20261208, "p5_004_s2")
    out = os.path.join(ROOT, "results", outname)
    pop = pe.demo_population(10, seed)
    runs = grid_p5_004(sample)
    todo = [(pop, tag, cfg, beh, bo, seed, os.path.join(out, tag)) for tag, cfg, beh, bo, _ in runs
            if not os.path.exists(os.path.join(out, tag, "registry.json"))]
    t0 = time.time()
    done = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tag, sec in ex.map(_one, todo):
            done.append(dict(tag=tag, seconds=sec))
            print(tag, round(sec), "s", round(time.time() - t0), flush=True)
    json.dump(dict(runs=[dict(tag=t, group=g, behaviour=b, behaviour_overrides={k: v for k, v in bo.items()}) for t, _, b, bo, g in runs],
                   n_pairs=10, seed=seed, schema_version=pe.SCHEMA_VERSION), open(os.path.join(out, "grid.json"), "w"), indent=2, default=str)
    return 0


def main(n_pairs: int = 10, seed: int = 20261207, outname: str = "p5_002"):
    out = os.path.join(ROOT, "results", outname)
    pop = pe.demo_population(n_pairs, seed)
    t0 = time.time()
    done = []
    runs = grid_p5_003() if outname == "p5_003" else grid()
    for tag, cfg, beh, bover, group in runs:
        if os.path.exists(os.path.join(out, tag, "registry.json")):
            continue
        tables, meta = pe.run_pilot(pop, cfg, bv.params_for(beh, **bover), seed, tag, os.path.join(out, tag), keep_events=True)
        done.append(dict(tag=tag, group=group, seconds=meta["seconds"], behaviour_overrides=bover))
        print(tag, meta["seconds"], "s", round(time.time() - t0), flush=True)
    json.dump(dict(runs=done, n_pairs=n_pairs, seed=seed, schema_version=pe.SCHEMA_VERSION), open(os.path.join(out, "grid.json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "p5_004":
        raise SystemExit(main_p5_004(a[1] if len(a) > 1 else "main"))
    raise SystemExit(main(int(a[0]) if a else 10, int(a[1]) if len(a) > 1 else 20261207, a[2] if len(a) > 2 else "p5_002"))
