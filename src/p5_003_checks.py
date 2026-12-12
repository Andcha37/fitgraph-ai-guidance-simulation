"""FG-P5-003 pilot checks (docs/validation_p3_006_prereg.md 3b-3f) over results/p5_003 (and results/p5_002 for R1).

Output: results/p5_003/checks.json (local). Engineering checks on synthetic demo persons; not main-experiment estimates.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_p5 as ap  # noqa: E402
import guidance_parser as gp  # noqa: E402
import p5_002_checks as c2  # noqa: E402
import p5_002_parser_regression as preg  # noqa: E402
import qualitative_guidance as qg  # noqa: E402
import run_pilot_grid as rg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = os.path.join(ROOT, "results", "p5_003")
OLD = os.path.join(ROOT, "results", "p5_002")
OUTS = ("e1RM_bench", "e1RM_squat", "e1RM_deadlift", "W", "SMM", "FM")


def _r(d, name):
    return c2._read(d, name)


def run_checks(tag: str) -> dict:
    d = os.path.join(NEW, tag)
    diag, ev, wk, dec, persons = (_r(d, k) for k in ("diagnostics", "events", "weekly", "decisions", "persons"))
    if diag is None:
        return dict(present=False)
    allw = diag[diag.world.isin(["A", "B"])]
    exc = allw.failure.astype(str).str.startswith("exception")
    ok = allw[~exc]
    valid = ok[ok.failure.isna()]
    prov = c2.PROV
    r = dict(present=True, n_person_worlds=int(len(ok)), setup_failures=int((diag.world == "both").sum()),
             setup_failure_reasons=diag[diag.world == "both"].failure.value_counts().to_dict(),
             state_errors=int(ok.failure.notna().sum()), exceptions=int(exc.sum()), exception_reasons=allw[exc].failure.value_counts().to_dict(),
             max_energy_residual=float(valid.max_energy_residual.max()) if len(valid) else None,
             leak_max_seconds=float(ok.leak_max_seconds.max()), events_rows=int(len(ev)) if ev is not None else 0,
             provenance=bool(ev is not None and all(c in ev and ev[c].notna().all() for c in prov) and wk is not None
                             and all(c in wk and wk[c].notna().all() for c in prov)),
             warning_A=int(ok[ok.world == "A"].warning.astype(bool).sum()), warning_B=int(ok[ok.world == "B"].warning.astype(bool).sum()),
             warning_causes=ok.first_warning.dropna().value_counts().to_dict(),
             protein_capped_days=int(ok.protein_capped_days.sum()) if "protein_capped_days" in ok else 0)
    if "null" in tag and len(ok):
        h = ok.pivot(index="pid", columns="world", values="traj_hash")
        r["null_identical"] = int((h.A == h.B).sum())
        r["null_pairs"] = int(len(h))
    ex = c2.executed_vs_n0(d)
    r["executed_minus_n0"] = ex.get("mean_diff")
    if wk is not None:
        a = wk[wk.world == "A"]
        w0 = persons.set_index("pid")
        last = a[a.week == a.week.max()].set_index("pid")
        r["A_W_drift_mean"] = float((last.W - w0.loc[last.index, "BW0"]).mean())
        tr = [c for c in wk.columns if c.startswith("trace_")] + ["protein_g_kg_7d"]
        r["trace_mean"] = {w: {c: float(wk[wk.world == w][c].mean()) for c in tr if c in wk} for w in ("A", "B")}
    po = _r(d, "pair_outcomes")
    if po is not None and len(po):
        pr = ap.paired(po, "lat")
        r["outcomes"] = {x.outcome: dict(n=int(x.n_valid), tau_mean=float(x.tau_mean), tau_sd=float(x.tau_sd), dA_mean=float(x.dA_mean),
                                         dB_mean=float(getattr(x, "dB_mean", np.nan))) for x in pr.itertuples()}
    return r


def r1() -> dict:
    out = {}
    for tag_new, tag_old in (("prior-mid_tau26", "beh-mid_tau26"), ("prior-null_tau26", "beh-null_tau26")):
        a, b = _r(os.path.join(NEW, tag_new), "diagnostics"), _r(os.path.join(OLD, tag_old), "diagnostics")
        if a is None or b is None:
            out[tag_new] = None
            continue
        key = ["pid", "world"]
        m = a[a.world.isin(["A", "B"])][key + ["traj_hash"]].merge(b[b.world.isin(["A", "B"])][key + ["traj_hash"]], on=key, suffixes=("_new", "_old"))
        out[tag_new] = dict(n=int(len(m)), identical=int((m.traj_hash_new == m.traj_hash_old).sum()))
    return out


def replay() -> dict:
    res = preg.run()
    gold = qg.load_gold()
    ag = qg.agreement(gold, res["log"])
    return dict(parser_version=gp.PARSER_VERSION, n_items=res["n_items"], coverage=res["coverage"], n_targets=res["n_targets_v2"],
                gold_n=ag["n"], gold_agree=ag["n_agree"], disagreements=[r for r in ag["rows"] if not r["agree"]],
                constructs_by_evaluable=ag["constructs_by_evaluable"])


def main() -> int:
    tags = [t for t, *_ in rg.grid_p5_003()]
    res = dict(runs={t: run_checks(t) for t in tags})
    runs = [v for v in res["runs"].values() if v.get("present")]
    res["n_present"] = len(runs)
    res["P1"] = len(runs) == len(tags) and all(v["state_errors"] == 0 and v["exceptions"] == 0 for v in runs)
    res["P2"] = all(v["max_energy_residual"] is None or v["max_energy_residual"] <= 1e-6 for v in runs)
    nulls = [v for k, v in res["runs"].items() if "null" in k and v.get("present")]
    res["P3"] = all(v["null_identical"] == v["null_pairs"] for v in nulls) and len(nulls) == 2
    res["P4"] = all(v["leak_max_seconds"] <= 0 for v in runs)
    res["P5_P6"] = all(v["events_rows"] > 0 and v["provenance"] for v in runs)
    ref = res["runs"].get("new-mid_tau26", {})
    res["P8"] = dict(executed_minus_n0=ref.get("executed_minus_n0"), A_W_drift=ref.get("A_W_drift_mean"),
                     pass_exec=ref.get("executed_minus_n0") is not None and abs(ref["executed_minus_n0"]) <= 0.25,
                     pass_drift=ref.get("A_W_drift_mean") is not None and abs(ref["A_W_drift_mean"]) <= 0.5)
    res["R1"] = r1()
    try:
        res["replay"] = replay()
    except Exception as e:  # stored items are local only
        res["replay"] = dict(error=f"{type(e).__name__}: {e}")
    os.makedirs(NEW, exist_ok=True)
    json.dump(res, open(os.path.join(NEW, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("n_present", "P1", "P2", "P3", "P4", "P5_P6", "P8", "R1")}, indent=1, default=float))
    rows = []
    for t, v in res["runs"].items():
        if not v.get("present"):
            continue
        o = v.get("outcomes", {})
        rows.append(dict(tag=t, fail=v["setup_failures"], se=v["state_errors"], exc=v["exceptions"], wA=v["warning_A"], wB=v["warning_B"],
                         ex_n0=round(v["executed_minus_n0"], 3) if v["executed_minus_n0"] is not None else None,
                         WdriftA=round(v.get("A_W_drift_mean", np.nan), 3),
                         **{f"dA_{k}": round(o[k]["dA_mean"], 3) for k in OUTS if k in o},
                         **{f"tau_{k}": round(o[k]["tau_mean"], 3) for k in OUTS if k in o}))
    t = pd.DataFrame(rows).set_index("tag")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(t.to_string())
    t.to_csv(os.path.join(NEW, "summary_table.csv"))
    print(json.dumps(res["replay"], indent=1, default=str)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
