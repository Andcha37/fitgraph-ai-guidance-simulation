"""FitGraph research — FG-P2-003-2 9.3: grip strength vs body composition and training frequency
(KNHANES 2022; the researcher runs it locally). Aggregate output only.

Per sex, survey-weighted (wt_bia) least squares of log(grip):
  M0 age + log W + H
  M1 M0 + ALM          M2 M0 + FFM (ALM and FFM are collinear: compared as alternatives)
  M3 M1 + RT-frequency indicators (BE5_1 3..6 vs 2)
Reported: coefficients, PSU-grouped 5-fold CV RMSE, partial R^2 of added terms, VIF and condition number,
and the weighted mean of the M1 residual by RT-frequency category. Grip relations are NOT bench/squat/deadlift
coefficients.

  python src/fitgraph_knhanes_grip_bodycomp.py --data-dir C:/Users/user/fitgraph-research-data/knhanes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitgraph_knhanes_audit as au  # noqa: E402
import fitgraph_knhanes_model_fit as mf  # noqa: E402

GB_VERSION = "0.1.0"
MODELS = {"M0": ["age", "logW", "HE_ht"], "M1": ["age", "logW", "HE_ht", "ALM"], "M2": ["age", "logW", "HE_ht", "BIA_FFM"],
          "M3": ["age", "logW", "HE_ht", "ALM", "rt3", "rt4", "rt5", "rt6"]}


def wls(X, y, w):
    Xc = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.solve((Xc.T * w) @ Xc, (Xc.T * w) @ y)
    r = y - Xc @ b
    return b, r


def vif(X, w):
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        _, r = wls(others, X[:, j], w)
        tss = np.average((X[:, j] - np.average(X[:, j], weights=w)) ** 2, weights=w)
        r2 = 1 - np.average(r ** 2, weights=w) / tss if tss > 0 else 0.0
        out.append(float(1 / max(1 - r2, 1e-12)))
    return out


def cond_number(X):
    Z = (X - X.mean(0)) / X.std(0)
    s = np.linalg.svd(np.column_stack([np.ones(len(Z)), Z]), compute_uv=False)
    return float(s.max() / s.min())


def cv_rmse(X, y, w, psu, k=5, seed=0):
    rng = np.random.default_rng(seed)
    ps = np.unique(psu)
    fold = dict(zip(ps, rng.permutation(len(ps)) % k))
    f = np.array([fold[p] for p in psu])
    pred = np.empty(len(y))
    for i in range(k):
        tr, te = f != i, f == i
        b, _ = wls(X[tr], y[tr], w[tr])
        pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ b
    return float(np.sqrt(np.average((y - pred) ** 2, weights=w)))


def analyse(d: pd.DataFrame, min_cell: int = 30) -> dict:
    out = {}
    for s in (1, 2):
        x = d[d.sex == s]
        if len(x) < min_cell:
            out[str(s)] = {"status": "NOT_EVALUATED"}
            continue
        y, w, psu = np.log(x.GRIP.to_numpy(float)), x.wt_bia.to_numpy(float), x.psu.to_numpy()
        res, rss = {}, {}
        for m, cols in MODELS.items():
            X = x[cols].to_numpy(float)
            b, r = wls(X, y, w)
            rss[m] = float(np.average(r ** 2, weights=w))
            res[m] = {"coef": dict(zip(["const"] + cols, np.round(b, 5).tolist())), "resid_sd": float(np.sqrt(rss[m])),
                      "cv_rmse_psu5": cv_rmse(X, y, w, psu), "vif": dict(zip(cols, np.round(vif(X, w), 2).tolist())),
                      "condition_number": cond_number(X)}
        res["partial_R2"] = {"ALM_given_M0": 1 - rss["M1"] / rss["M0"], "FFM_given_M0": 1 - rss["M2"] / rss["M0"],
                             "RT_given_M1": 1 - rss["M3"] / rss["M1"]}
        _, r1 = wls(x[MODELS["M1"]].to_numpy(float), y, w)
        byrt = {}
        for c in (2, 3, 4, 5, 6):
            m = (x.BE5_1 == c).to_numpy()
            byrt[str(c)] = {"n": int(m.sum()), "mean_resid_log": float(np.average(r1[m], weights=w[m]))} if m.sum() >= min_cell else {"n": "<30"}
        res["M1_residual_by_RT_category"] = byrt
        res["n"] = int(len(x))
        out[str(s)] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/v003_2/grip_bodycomp_2022.json"))
    a = ap.parse_args(argv)
    au.assert_outside_repo(a.data_dir)
    F = mf.prep_year(au.read_table(au.find_file(a.data_dir, "HN22_ALL")), "2022")
    m = F["pop"] & F["bia_ok"] & F["grip_cov"] & F.wt_bia.gt(0) & F[["GRIP", "HE_wt", "HE_ht", "ALM", "BIA_FFM"]].notna().all(axis=1) & F.GRIP.gt(0)
    d = F[m].copy()
    for c in (3, 4, 5, 6):
        d[f"rt{c}"] = (d.BE5_1 == c).astype(float)
    res = {"script": "fitgraph_knhanes_grip_bodycomp.py", "version": GB_VERSION, "year": 2022, "weight": "wt_bia",
           "result": analyse(d), "note": "Cross-sectional; grip relations are not three-lift coefficients."}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"Wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
