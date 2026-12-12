"""FG-P5-002 pilot checks P1-P8 (docs/validation_p3_005_prereg.md section 4) over results/p5_002 vs results/p5_001.

Output: results/p5_002/checks.json (local). Engineering checks on synthetic demo persons; not main-experiment estimates.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_p5 as ap  # noqa: E402
import run_pilot_grid as rg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = os.path.join(ROOT, "results", "p5_002")
OLD = os.path.join(ROOT, "results", "p5_001")
PROV = ("run_id", "scenario_id", "pid", "world", "analytics_source", "guidance_source", "schema_version")


def _read(d, name):
    p = os.path.join(d, f"{name}.csv.gz")
    return pd.read_csv(p, low_memory=False) if os.path.exists(p) else None


def executed_vs_n0(d: str) -> dict:
    w, p = _read(d, "weekly"), _read(d, "persons")
    if w is None or p is None:
        return {}
    a = w[w.world == "A"].groupby("pid").sessions.mean().rename("exec_mean")
    m = p.set_index("pid")[["n0"]].join(a, how="inner")
    out = dict(n=len(m), mean_n0=float(m.n0.mean()), mean_executed=float(m.exec_mean.mean()), mean_diff=float((m.exec_mean - m.n0).mean()),
               rel_diff=float((m.exec_mean / m.n0 - 1).mean()))
    if "n_plan_mean" in p:
        pp_ = p.set_index("pid")
        reach = m.index[(pp_.loc[m.index, "n_plan_mean"] <= 7).to_numpy()]
        out["mean_diff_reachable"] = float((m.loc[reach, "exec_mean"] - m.loc[reach, "n0"]).mean()) if len(reach) else None
        out["n_shortfall"] = int((pp_.loc[m.index, "plan_shortfall"] > 0).sum())
    return out


def main() -> int:
    tags = [t for t, *_ in rg.grid()]
    core = [t for t, _, _, _, g in rg.grid() if g == "core"]
    res = dict(n_runs_expected=len(tags), n_core=len(core), runs={})
    for tag in tags:
        d = os.path.join(NEW, tag)
        diag, ev = _read(d, "diagnostics"), _read(d, "events")
        wk, dec, persons = _read(d, "weekly"), _read(d, "decisions"), _read(d, "persons")
        if diag is None:
            res["runs"][tag] = dict(present=False)
            continue
        allw = diag[diag.world.isin(["A", "B"])]
        exc = allw.failure.astype(str).str.startswith("exception")
        ok = allw[~exc]
        valid = ok[ok.failure.isna()]
        r = dict(present=True,
                 P1_n_person_worlds=int(len(ok)), P1_setup_failures=int((diag.world == "both").sum()),
                 P1_state_errors=int(ok.failure.notna().sum()), P1_exceptions=int(exc.sum()),
                 P1_exception_reasons=allw[exc].failure.value_counts().to_dict(),
                 protein_capped_days=int(ok.protein_capped_days.sum()) if "protein_capped_days" in ok else 0,
                 P2_max_energy_residual=float(valid.max_energy_residual.max()) if len(valid) else None,
                 P4_leak_max_seconds=float(ok.leak_max_seconds.max()),
                 P5_events_rows=int(len(ev)) if ev is not None else 0,
                 P6_events=bool(ev is not None and all(c in ev and ev[c].notna().all() for c in PROV)),
                 P6_weekly=bool(wk is not None and all(c in wk and wk[c].notna().all() for c in PROV)),
                 P6_decisions=bool(dec is not None and (len(dec) == 0 or all(c in dec and dec[c].notna().all() for c in PROV))),
                 P7_valid_A=int(valid[valid.world == "A"].shape[0]), P7_valid_B=int(valid[valid.world == "B"].shape[0]),
                 P7_warning_A=int(ok[ok.world == "A"].warning.astype(bool).sum()), P7_warning_B=int(ok[ok.world == "B"].warning.astype(bool).sum()),
                 P7_warning_causes=ok.first_warning.dropna().value_counts().to_dict(),
                 P7_legacy_W_exit_A=int((~ok[ok.world == "A"].legacy_W_valid.astype(bool)).sum()),
                 P7_legacy_W_exit_B=int((~ok[ok.world == "B"].legacy_W_valid.astype(bool)).sum()),
                 P7_composition_missing=int((persons.composition_status == "composition_missing").sum()) if persons is not None and "composition_status" in persons else None,
                 P7_setup_failure_reasons=diag[diag.world == "both"].failure.value_counts().to_dict())
        if tag.startswith("beh-null") and len(ok):
            h = ok.pivot(index="pid", columns="world", values="traj_hash")
            r["P3_null_identical_pairs"] = int((h.A == h.B).sum())
            r["P3_null_pairs"] = int(len(h))
        res["runs"][tag] = r
    runs = [v for v in res["runs"].values() if v.get("present")]
    res["P1"] = all(v["P1_n_person_worlds"] > 0 for v in runs) and len(runs) == len(tags)
    res["P2"] = all(v["P2_max_energy_residual"] is None or v["P2_max_energy_residual"] <= 1e-6 for v in runs)
    nulls = [v for k, v in res["runs"].items() if k.startswith("beh-null") and v.get("present")]
    res["P3"] = all(v["P3_null_identical_pairs"] == v["P3_null_pairs"] for v in nulls) and len(nulls) == 3
    res["P4"] = all(v["P4_leak_max_seconds"] < 0 for v in runs)
    res["P5"] = all(v["P5_events_rows"] > 0 for v in runs) and len(runs) == len(tags)
    res["P6"] = all(v["P6_events"] and v["P6_weekly"] and v["P6_decisions"] for v in runs)
    # P8: old vs new tau (mid, tau 26) and executed sessions vs n0
    cmp = {}
    for name, d in (("old_p5_001", OLD), ("new_p5_002", NEW)):
        po = _read(os.path.join(d, "beh-mid_tau26"), "pair_outcomes")
        if po is not None:
            pr = ap.paired(po, "lat")
            cmp[name] = {r.outcome: dict(n=int(r.n_valid), tau_mean=r.tau_mean, tau_sd=r.tau_sd, dA_mean=r.dA_mean) for r in pr.itertuples()}
            cmp[name]["executed_vs_n0"] = executed_vs_n0(os.path.join(d, "beh-mid_tau26"))
    res["P8"] = cmp
    os.makedirs(NEW, exist_ok=True)
    json.dump(res, open(os.path.join(NEW, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("P1", "P2", "P3", "P4", "P5", "P6")}, indent=1))
    print(json.dumps(res["P8"], indent=1, default=float))
    t = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)} for k, v in res["runs"].items()}).T
    pd.set_option("display.width", 250)
    print(t[["P1_setup_failures", "P1_state_errors", "P1_exceptions", "protein_capped_days", "P7_valid_A", "P7_valid_B", "P7_warning_A", "P7_warning_B", "P7_legacy_W_exit_A", "P7_legacy_W_exit_B", "P5_events_rows"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
