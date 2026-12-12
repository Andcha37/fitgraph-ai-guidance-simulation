"""FG-P5-004 pilot checks (docs/validation_p3_007_prereg.md section 3) over results/p5_004 and results/p5_004_s2.

V2 R1' (p5003-* reproduce results/p5_003/new-* bitwise), P1-P8 of FG-P5-003 for every run, V7 energy, V10 null/ordering,
V11 old vs new (52 weeks), V12 separate sample, V4 SMARTER 12-month contrast, re-verification of the c2cc09c findings.
Output: results/p5_004/checks.json, summary_table.csv (local). Engineering checks on synthetic demo persons.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_003_checks as c3  # noqa: E402
import run_pilot_grid as rg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(ROOT, "results", "p5_004")
S2 = os.path.join(ROOT, "results", "p5_004_s2")
OLD = os.path.join(ROOT, "results", "p5_003")
OUTS = c3.OUTS


def checks_dir(base: str, tags: list) -> dict:
    c3.NEW = base
    runs = {t: c3.run_checks(t) for t in tags}
    pres = [v for v in runs.values() if v.get("present")]
    nulls = [v for k, v in runs.items() if "null" in k and v.get("present")]
    return dict(runs=runs, n_present=len(pres), n_expected=len(tags),
                P1=len(pres) == len(tags) and all(v["state_errors"] == 0 and v["exceptions"] == 0 and v["setup_failures"] == 0 for v in pres),
                V7_energy=max(v["max_energy_residual"] for v in pres if v["max_energy_residual"] is not None) if pres else None,
                P3_null=[(v["null_identical"], v["null_pairs"]) for v in nulls],
                P4_leak=all(v["leak_max_seconds"] <= 0 for v in pres),
                P5_P6=all(v["events_rows"] > 0 and v["provenance"] for v in pres))


def r1prime() -> dict:
    out = {}
    for new, old in (("p5003-mid_tau26", "new-mid_tau26"), ("p5003-null_tau26", "new-null_tau26")):
        a, b = c3._r(os.path.join(MAIN, new), "diagnostics"), c3._r(os.path.join(OLD, old), "diagnostics")
        if a is None or b is None:
            out[new] = None
            continue
        key = ["pid", "world"]
        m = a[a.world.isin(["A", "B"])][key + ["traj_hash"]].merge(b[b.world.isin(["A", "B"])][key + ["traj_hash"]], on=key, suffixes=("_new", "_old"))
        out[new] = dict(n=int(len(m)), identical=int((m.traj_hash_new == m.traj_hash_old).sum()))
    return out


def outcome_table(runs: dict) -> pd.DataFrame:
    rows = []
    for t, v in runs.items():
        if not v.get("present"):
            continue
        o = v.get("outcomes", {})
        rows.append(dict(tag=t, fail=v["setup_failures"], se=v["state_errors"], exc=v["exceptions"], wA=v["warning_A"], wB=v["warning_B"],
                         ex_n0=round(v["executed_minus_n0"], 3) if v["executed_minus_n0"] is not None else None,
                         WdriftA=round(v.get("A_W_drift_mean", np.nan), 3),
                         **{f"dA_{k}": round(o[k]["dA_mean"], 3) for k in OUTS if k in o},
                         **{f"tau_{k}": round(o[k]["tau_mean"], 3) for k in OUTS if k in o},
                         **{f"sd_{k}": round(o[k]["tau_sd"], 3) for k in OUTS if k in o}))
    return pd.DataFrame(rows).set_index("tag")


def old_vs_new(t: pd.DataFrame) -> dict:
    """V11: FG-P5-003 reference (results/p5_003/new-mid_tau*) vs FG-P5-004 reference (ref-mid_tau*)."""
    c3.NEW = OLD
    out = {}
    for tau in ("8", "26", "52"):
        o = c3.run_checks(f"new-mid_tau{tau}")
        tag = f"ref-mid_tau{tau}"
        if not o.get("present") or tag not in t.index:
            continue
        out[f"tau{tau}"] = {k: dict(old_dA=o["outcomes"][k]["dA_mean"], new_dA=float(t.loc[tag, f"dA_{k}"]),
                                    old_tau=o["outcomes"][k]["tau_mean"], new_tau=float(t.loc[tag, f"tau_{k}"])) for k in OUTS}
    return out


def logging_share(base: str, tag: str) -> dict:
    w = c3._r(os.path.join(base, tag), "weekly")
    if w is None or "logging_on" not in w:
        return {}
    last = w[w.week == w.week.max()]
    return dict(share_logging_at_52=float(last.logging_on.astype(bool).mean()))


def smarter_contrast(base: str, tag: str = "ref-mid_tau26") -> dict:
    """V4: SMARTER (feedback vs self-monitoring) 12-month weight change difference -0.27 % (-1.57, 1.03). The model contrast
    is B - A in % of baseline weight (Guidance + Analytics vs Analytics only), a looser analogue; inside-the-CI is reported."""
    po = c3._r(os.path.join(base, tag), "pair_outcomes")
    if po is None:
        return {}
    d = (po["W_lat_B52"] - po["W_lat_A52"]) / po["W_lat_0"] * 100.0
    m = float(d.mean())
    return dict(model_pct=m, sd=float(d.std(ddof=1)), obs=(-0.27, -1.57, 1.03), inside=bool(-1.57 <= m <= 1.03))


def main() -> int:
    tags = [t for t, *_ in rg.grid_p5_004("main")]
    res = checks_dir(MAIN, tags)
    res["R1prime"] = r1prime()
    t = outcome_table(res["runs"])
    res["V11_old_vs_new"] = old_vs_new(t)
    res["logging"] = {k: logging_share(MAIN, k) for k in ("ref-mid_tau26", "scen-logging-beginner", "scen-logging-advanced")}
    res["V4_smarter"] = smarter_contrast(MAIN)
    tags2 = [t_ for t_, *_ in rg.grid_p5_004("s2")]
    if os.path.isdir(S2):
        res["V12"] = checks_dir(S2, tags2)
        res["V12"]["table"] = outcome_table(res["V12"]["runs"]).reset_index().to_dict("records")
        res["V12"]["V4_smarter"] = smarter_contrast(S2)
        del res["V12"]["runs"]
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    cols = ["fail", "se", "exc", "wA", "wB", "ex_n0", "WdriftA"] + [f"dA_{k}" for k in OUTS] + [f"tau_{k}" for k in OUTS]
    print(t[cols].to_string())
    t.to_csv(os.path.join(MAIN, "summary_table.csv"))
    ref = res["runs"].get("ref-mid_tau26", {})
    res["P8"] = dict(executed_minus_n0=ref.get("executed_minus_n0"), A_W_drift=ref.get("A_W_drift_mean"))
    res_small = {k: v for k, v in res.items() if k != "runs"}
    json.dump(res, open(os.path.join(MAIN, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res_small.items() if k != "V12"}, indent=1, default=float))
    if "V12" in res:
        print(json.dumps({k: v for k, v in res["V12"].items() if k != "table"}, indent=1, default=float))
        print(pd.DataFrame(res["V12"]["table"]).set_index("tag")[cols].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
