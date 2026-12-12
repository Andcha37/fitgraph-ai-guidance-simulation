"""FG-P5-001a analysis pipeline (v0.2 result contract) over the pilot grid.

Per scenario: paired effects tau = Y_B52 - Y_A52, changes Delta^w = Y_w52 - Y_0, quantiles, MCSE = s_tau/sqrt(N),
subgroup m^w(c) and tau(c), population re-weighting tau(P) (cell weights keep the within-cell joint distribution),
validity/missingness per world. Pilot numbers are engineering outputs under mock Analytics/Guidance and synthetic
persons; they are not main-experiment estimates.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIL = os.path.join(ROOT, "results", sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "p5_001")   # p5_002: FG-P5-002 grid
Y = ("e1RM_bench", "e1RM_squat", "e1RM_deadlift", "W", "SMM", "FM")
MCSE_TARGET = dict(e1RM_bench=0.25, e1RM_squat=0.25, e1RM_deadlift=0.25, W=0.10, SMM=0.05, FM=0.10)   # kg, proposal (L3)


def _q(v, q):
    return float(np.quantile(v, q)) if len(v) else None


def paired(po: pd.DataFrame, kind: str = "lat") -> pd.DataFrame:
    rows = []
    for y in Y:
        if kind == "lat":
            a, b, y0 = po.get(f"{y}_lat_A52"), po.get(f"{y}_lat_B52"), po.get(f"{y}_lat_0")
        elif kind == "std":
            if not y.startswith("e1RM"):
                a, b = po.get(f"{y}_obs_A52"), po.get(f"{y}_obs_B52")
            else:
                l = y.split("_")[1]
                a, b = po.get(f"e1RM_{l}_std_A52"), po.get(f"e1RM_{l}_std_B52")
            y0 = po.get(f"{y}_lat_0") if not y.startswith("e1RM") else po.get(f"e1RM_{y.split('_')[1]}_std_0")
        if a is None or b is None:
            continue
        a, b, y0 = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce"), pd.to_numeric(y0, errors="coerce")
        ok = a.notna() & b.notna()
        t = (b - a)[ok].to_numpy(float)
        dA = (a - y0)[ok & y0.notna()].to_numpy(float)
        dB = (b - y0)[ok & y0.notna()].to_numpy(float)
        n = len(t)
        sd = float(np.std(t, ddof=1)) if n > 1 else None
        rows.append(dict(outcome=y, kind=kind, n_valid=n, n_missing=int((~ok).sum()), tau_mean=float(t.mean()) if n else None, tau_sd=sd,
                         tau_median=_q(t, .5), tau_q10=_q(t, .1), tau_q90=_q(t, .9), mcse=(sd / np.sqrt(n)) if sd is not None else None,
                         dA_mean=float(dA.mean()) if len(dA) else None, dB_mean=float(dB.mean()) if len(dB) else None,
                         share_tau_pos=float((t > 0).mean()) if n else None, share_tau_neg=float((t < 0).mean()) if n else None))
    return pd.DataFrame(rows)


def groups(po: pd.DataFrame) -> dict:
    g = {}
    g["sex"] = po.sex
    g["age"] = pd.cut(po.age, [0, 39.99, 200], labels=["<40", ">=40"])
    for c in ("BW0", "F0", "M0", "S0_bench", "S0_squat", "S0_deadlift"):
        g[c] = pd.qcut(po[c].rank(method="first"), 3, labels=["T1", "T2", "T3"]) if po[c].notna().sum() >= 3 else pd.Series(["all"] * len(po))
    g["n0"] = pd.cut(po.n0, [0, 2, 4, 7], labels=["1-2", "3-4", "5-7"])
    g["sleep0"] = pd.cut(po.sleep0, [0, 6.99, 24], labels=["<7h", ">=7h"])
    g["caffeine0"] = np.where(po.caffeine0 > 0, "consumer", "none")
    return g


def subgroup_summary(po: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gname, lab in groups(po).items():
        lab = pd.Series(np.asarray(lab, dtype=object), index=po.index)
        for level in pd.unique(lab.dropna()):
            sub = po[lab == level]
            for y in Y:
                a, b, y0 = sub.get(f"{y}_lat_A52"), sub.get(f"{y}_lat_B52"), sub.get(f"{y}_lat_0")
                ok = a.notna() & b.notna()
                if ok.sum() == 0:
                    continue
                rows.append(dict(characteristic=gname, level=str(level), outcome=y, n=int(ok.sum()), mA=float((a - y0)[ok].mean()),
                                 mB=float((b - y0)[ok].mean()), tau=float((b - a)[ok].mean())))
    return pd.DataFrame(rows)


def population_sensitivity(po: pd.DataFrame) -> pd.DataFrame:
    """tau(P) = sum_c w_c tau(c) by re-weighting cells; within-cell joint distribution is kept (no marginal resampling)."""
    rows = []
    targets = {"male_share": [0.3, 0.5, 0.7], "age>=40_share": [0.3, 0.5, 0.7], "n0>=5_share": [0.1, 0.3, 0.5]}
    cell = dict(male_share=(po.sex == "M"), **{"age>=40_share": po.age >= 40, "n0>=5_share": po.n0 >= 5})
    for name, shares in targets.items():
        inc = cell[name].to_numpy()
        p_s = inc.mean()
        for sh in shares:
            if p_s in (0, 1):
                rows.append(dict(reweight=name, target_share=sh, sample_share=float(p_s), note="cell empty in sample: not estimable"))
                continue
            w = np.where(inc, sh / p_s, (1 - sh) / (1 - p_s))
            ess = w.sum() ** 2 / (w ** 2).sum()
            r = dict(reweight=name, target_share=sh, sample_share=float(p_s), ess=float(ess))
            for y in Y:
                t = (po[f"{y}_lat_B52"] - po[f"{y}_lat_A52"]).to_numpy(float)
                ok = np.isfinite(t)
                r[f"tau_{y}"] = float(np.sum(w[ok] * t[ok]) / np.sum(w[ok])) if ok.any() else None
            rows.append(r)
    return pd.DataFrame(rows)


def scenario_table() -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(os.path.join(PIL, "*", "pair_outcomes.csv.gz"))):
        tag = os.path.basename(os.path.dirname(d))
        po = pd.read_csv(d)
        diag = pd.read_csv(os.path.join(os.path.dirname(d), "diagnostics.csv.gz"))
        pr = paired(po, "lat")
        ps = paired(po, "std")
        for _, r in pr.iterrows():
            s = ps[ps.outcome == r.outcome]
            rows.append(dict(scenario=tag, outcome=r.outcome, n=r.n_valid, tau_mean_latent=r.tau_mean, tau_sd_latent=r.tau_sd, mcse_latent=r.mcse,
                             tau_q10=r.tau_q10, tau_q90=r.tau_q90, dA_mean_latent=r.dA_mean, dB_mean_latent=r.dB_mean,
                             tau_mean_observed=float(s.tau_mean.iloc[0]) if len(s) and s.tau_mean.iloc[0] is not None else None,
                             n_observed=int(s.n_valid.iloc[0]) if len(s) else 0,
                             guard_exit_A=int((~diag[diag.world == "A"].guard_valid.astype(bool)).sum()) if "guard_valid" in diag else None,
                             guard_exit_B=int((~diag[diag.world == "B"].guard_valid.astype(bool)).sum()) if "guard_valid" in diag else None,
                             warning_A=int(diag[diag.world == "A"].warning.astype(bool).sum()) if "warning" in diag else None,
                             warning_B=int(diag[diag.world == "B"].warning.astype(bool).sum()) if "warning" in diag else None,
                             run_failures=int(diag.failure.notna().sum())))
    return pd.DataFrame(rows)


def main():
    st = scenario_table()
    st.to_csv(os.path.join(PIL, "scenario_summary.csv"), index=False)
    out = {}
    for d in sorted(glob.glob(os.path.join(PIL, "*", "pair_outcomes.csv.gz"))):
        sd = os.path.dirname(d)
        po = pd.read_csv(d)
        subgroup_summary(po).to_csv(os.path.join(sd, "subgroup_summary.csv"), index=False)
        population_sensitivity(po).to_csv(os.path.join(sd, "population_sensitivity.csv"), index=False)
        pd.concat([paired(po, "lat"), paired(po, "std")]).to_csv(os.path.join(sd, "paired_summary.csv"), index=False)
    # sample size and cost from the mid scenario
    mid = st[st.scenario == "beh-mid_tau26"]
    ss = []
    for _, r in mid.iterrows():
        tgt = MCSE_TARGET[r.outcome]
        n_req = int(np.ceil((r.tau_sd_latent / tgt) ** 2)) if r.tau_sd_latent and r.tau_sd_latent > 0 else None
        ss.append(dict(outcome=r.outcome, pilot_sd_tau=r.tau_sd_latent, mcse_target_kg=tgt, N_pairs_required=n_req))
    out["sample_size_mid"] = ss
    json.dump(out, open(os.path.join(PIL, "analysis.json"), "w"), indent=2, default=float)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(st[["scenario", "outcome", "n", "tau_mean_latent", "tau_sd_latent", "dA_mean_latent", "dB_mean_latent", "tau_mean_observed", "n_observed", "guard_exit_A", "guard_exit_B", "warning_A", "warning_B", "run_failures"]].round(3).to_string())
    print(json.dumps(ss, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
