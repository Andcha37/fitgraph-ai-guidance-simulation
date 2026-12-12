"""FitGraph research — FG-P2-003-1 Workstream D: population model additions (researcher runs locally).
Aggregate output only (coefficients, weighted quantiles of cells with n >= 100, comparison metrics).

D-RT  P(BE5 category | sex, age, log W, PBF): weighted multinomial logistic per sex, fit on 2022
      (wt_bia, BIA sample), compared on 2023 (wt_itvex, PROVISIONAL BIA weight) with a 2022 sex x 10-year
      categorical baseline by weighted log-loss. Adoption also needs the model-implied BE5 shares per
      sex x 10-year band (averaged over the pooled 2022-2024 population) within 2 percentage points of the
      observed shares. Cross-sectional association; not a causal effect of training.
D-W   Weight tails: current (H, log W) bivariate normal (fit_2022_2023) vs a sex x 10-year empirical
      quantile model (p5..p95 every 5 points of H and W, Gaussian copula with a normal-score correlation),
      both fit on 2022-2023 and compared on 2024 p5/p95. Adopted only if mean absolute relative error of
      p5/p95 falls by >= 20% and the H-W correlation is preserved within 0.03.

Usage:
  python src/fitgraph_knhanes_popfit_v2.py --data-dir C:/Users/user/fitgraph-research-data/knhanes \
      --params results/knhanes_model_params.json --out results/v003_1/popfit_v2.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitgraph_knhanes_audit as au  # noqa: E402
import fitgraph_knhanes_model_fit as mf  # noqa: E402

PF2_VERSION = "0.1.0"
CATS = [2, 3, 4, 5, 6]
AGE10 = mf.AGE10
QW = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
MIN_Q_CELL = 100
_nd = NormalDist()


# ------------------------------------------------------------------ multinomial logistic (numpy IRLS)
def design(df: pd.DataFrame, center: dict | None = None) -> tuple[np.ndarray, dict]:
    raw = np.column_stack([df.age.to_numpy(float), np.log(df.HE_wt.to_numpy(float)), df.BIA_PBF.to_numpy(float)])
    if center is None:
        center = {"mean": raw.mean(0).tolist(), "sd": raw.std(0).tolist(), "vars": ["age", "logW", "PBF"]}
    z = (raw - np.array(center["mean"])) / np.array(center["sd"])
    return np.column_stack([np.ones(len(df)), z]), center


def mnl_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-4, iters: int = 100) -> np.ndarray:
    """Weighted multinomial logit, reference = first category. Returns B (p x (K-1))."""
    K = len(CATS)
    Y = np.column_stack([(y == c).astype(float) for c in CATS])
    p = X.shape[1]
    B = np.zeros((p, K - 1))
    w = w / w.mean()
    for _ in range(iters):
        P = mnl_prob(X, B)
        G = X.T @ ((Y[:, 1:] - P[:, 1:]) * w[:, None])
        H = np.zeros((p * (K - 1), p * (K - 1)))
        for a in range(K - 1):
            for b in range(K - 1):
                d = P[:, a + 1] * ((a == b) - P[:, b + 1]) * w
                H[a * p:(a + 1) * p, b * p:(b + 1) * p] = (X.T * d) @ X
        H += ridge * np.eye(H.shape[0])
        step = np.linalg.solve(H, G.T.reshape(-1) - ridge * B.T.reshape(-1))
        B += step.reshape(K - 1, p).T
        if np.abs(step).max() < 1e-9:
            break
    return B


def mnl_prob(X: np.ndarray, B: np.ndarray) -> np.ndarray:
    eta = np.column_stack([np.zeros(len(X)), X @ B])
    eta -= eta.max(1, keepdims=True)
    e = np.exp(eta)
    return e / e.sum(1, keepdims=True)


def wlogloss(P: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    idx = np.array([CATS.index(int(v)) for v in y])
    return float(-np.average(np.log(np.clip(P[np.arange(len(y)), idx], 1e-12, 1)), weights=w))


def d_rt(frames: dict, min_cell: int) -> dict:
    F22, F23 = frames["2022"], frames["2023"]
    out = {"note": "Cross-sectional association within sex; not causal. 2023 weight is provisional (wt_itvex)."}
    P3 = mf.pool(frames, ["2022", "2023", "2024"], ["wt_itvex"])
    P3["a10"] = mf.band_of(P3.age, AGE10)
    adopt = True
    for s in (1, 2):
        ok = lambda F: F["pop"] & F["bia_ok"] & (F.sex == s) & F[["HE_wt", "BIA_PBF"]].notna().all(axis=1)
        tr = F22[ok(F22) & F22.wt_bia.gt(0)]
        te = F23[ok(F23) & F23.wt_itvex.gt(0)]
        if min(len(tr), len(te)) < min_cell:
            out[str(s)] = {"status": "NOT_EVALUATED"}
            adopt = False
            continue
        X, ctr = design(tr)
        B = mnl_fit(X, tr.BE5_1.to_numpy(), tr.wt_bia.to_numpy(float))
        Xt, _ = design(te, ctr)
        ll_m = wlogloss(mnl_prob(Xt, B), te.BE5_1.to_numpy(), te.wt_itvex.to_numpy(float))
        tr_a10 = mf.band_of(tr.age, AGE10)
        base = {}
        for lo, hi in AGE10:
            m = tr_a10 == f"{lo}-{hi}"
            base[f"{lo}-{hi}"] = np.array([tr.wt_bia[m & (tr.BE5_1 == c)].sum() for c in CATS]) / tr.wt_bia[m].sum()
        te_a10 = mf.band_of(te.age, AGE10)
        Pb = np.vstack([base[a] for a in te_a10])
        ll_b = wlogloss(Pb, te.BE5_1.to_numpy(), te.wt_itvex.to_numpy(float))
        # model-implied vs observed shares over the pooled population with BIA covariates
        pp = P3[P3["pop"] & P3["bia_ok"] & (P3.sex == s) & P3[["HE_wt", "BIA_PBF"]].notna().all(axis=1)]
        Xp, _ = design(pp, ctr)
        Pp = mnl_prob(Xp, B)
        diff = {}
        for lo, hi in AGE10:
            m = (pp.a10 == f"{lo}-{hi}").to_numpy()
            if m.sum() < min_cell:
                continue
            w = pp.wt_itvex.to_numpy(float)[m]
            imp = np.average(Pp[m], axis=0, weights=w)
            obs = np.array([w[(pp.BE5_1.to_numpy()[m] == c)].sum() for c in CATS]) / w.sum()
            diff[f"{lo}-{hi}"] = float(np.abs(imp - obs).max() * 100)
        ok_s = (ll_m < ll_b) and all(v <= 2.0 for v in diff.values())
        adopt &= ok_s
        out[str(s)] = {"n_fit": int(len(tr)), "n_eval": int(len(te)), "center": ctr, "coef": B.round(5).tolist(),
                       "coef_layout": "rows = [const, z_age, z_logW, z_PBF]; columns = BE5 categories 3,4,5,6 vs 2",
                       "logloss_2023_model": ll_m, "logloss_2023_baseline": ll_b,
                       "max_share_diff_pp_by_a10": diff, "criteria_met": ok_s}
    out["adopt"] = bool(adopt)
    return out


# ------------------------------------------------------------------ weight tails
def wquant(y, w, qs):
    return au.weighted_quantiles(np.asarray(y, float), np.asarray(w, float), qs)


def normal_scores(x, w):
    o = np.argsort(x)
    cw = np.empty(len(x))
    cw[o] = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.array([_nd.inv_cdf(min(max(v, 1e-9), 1 - 1e-9)) for v in cw])


def d_w(frames: dict, params: dict, min_cell: int) -> dict:
    P2 = mf.pool(frames, ["2022", "2023"], ["wt_itvex"])
    F24 = frames["2024"]
    out = {"cells": {}, "note": "Quantile knots exported only for cells with n >= %d" % MIN_Q_CELL}
    err_cur, err_new, corr_ok = [], [], True
    hw = (params.get("params", params))["hw"]["fit_2022_2023"]
    for s in (1, 2):
        for lo, hi in AGE10:
            key = f"{s}|{lo}-{hi}"
            m2 = P2["pop"] & (P2.sex == s) & P2.age.between(lo, hi) & P2[["HE_ht", "HE_wt"]].notna().all(axis=1)
            m4 = F24["pop"] & (F24.sex == s) & F24.age.between(lo, hi) & F24[["HE_ht", "HE_wt"]].notna().all(axis=1)
            n2, n4 = int(m2.sum()), int(m4.sum())
            if n2 < MIN_Q_CELL or n4 < min_cell or not isinstance(hw.get(key, {}).get("mean"), list):
                out["cells"][key] = {"status": "NOT_EVALUATED", "n_fit": n2 if n2 >= min_cell else "<30"}
                continue
            d2, w2 = P2[m2], P2.wt_itvex[m2].to_numpy(float)
            qh, qw = wquant(d2.HE_ht, w2, QW), wquant(d2.HE_wt, w2, QW)
            rho = float(np.corrcoef(normal_scores(d2.HE_ht.to_numpy(float), w2), normal_scores(d2.HE_wt.to_numpy(float), w2))[0, 1])
            obs = wquant(F24.HE_wt[m4], F24.wt_itvex[m4], [0.05, 0.95])
            mu, sd = hw[key]["mean"][1], math.sqrt(hw[key]["cov"][1][1])
            cur = [math.exp(mu - 1.6448536 * sd), math.exp(mu + 1.6448536 * sd)]
            new = [qw[0], qw[-1]]
            ec = [abs(a - b) / b for a, b in zip(cur, obs)]
            en = [abs(a - b) / b for a, b in zip(new, obs)]
            err_cur += ec
            err_new += en
            # correlation preservation: simulate the copula model, compare Pearson(H, logW) with the data
            rng = np.random.default_rng(s * 100 + lo)
            z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 50_000)
            u = np.array([[_nd.cdf(a), _nd.cdf(b)] for a, b in z[:5000]])
            hs = np.interp(u[:, 0], QW, qh)
            ws = np.interp(u[:, 1], QW, qw)
            sim_r = float(np.corrcoef(hs, np.log(ws))[0, 1])
            hw_r = float(hw[key]["cov"][0][1] / math.sqrt(hw[key]["cov"][0][0] * hw[key]["cov"][1][1]))
            dat_r = float(au.weighted_corr(pd.DataFrame({"h": d2.HE_ht, "lw": np.log(d2.HE_wt)}), pd.Series(w2, index=d2.index)).iloc[0, 1])
            corr_ok &= abs(sim_r - dat_r) <= 0.03
            out["cells"][key] = {"n_fit": n2, "n_eval": n4, "H_q": dict(zip(map(str, QW), qh)), "W_q": dict(zip(map(str, QW), qw)),
                                 "rho_normal_score": rho, "eval_2024_W_p5_p95": obs, "current_p5_p95": cur, "new_p5_p95": new,
                                 "rel_err_current": ec, "rel_err_new": en, "corr_H_logW": {"data": dat_r, "copula_sim": sim_r, "current_bvn": hw_r}}
    if err_cur:
        mc, mn = float(np.mean(err_cur)), float(np.mean(err_new))
        out["mean_abs_rel_err_p5_p95"] = {"current": mc, "new": mn, "reduction": 1 - mn / mc}
        out["adopt"] = bool((1 - mn / mc) >= 0.20 and corr_ok)
        out["corr_preserved_within_0.03"] = bool(corr_ok)
    else:
        out["adopt"] = False
    out["tails_note"] = "Beyond p5/p95 the empirical model needs a tail assumption (normal tails on the log scale)."
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--params", type=Path, default=Path("results/knhanes_model_params.json"))
    ap.add_argument("--out", type=Path, default=Path("results/v003_1/popfit_v2.json"))
    ap.add_argument("--min-cell", type=int, default=30)
    a = ap.parse_args(argv)
    au.assert_outside_repo(a.data_dir)
    frames = {}
    for y in ("2022", "2023", "2024"):
        frames[y] = mf.prep_year(au.read_table(au.find_file(a.data_dir, f"HN{y[2:]}_ALL")), y)
    params = json.loads(a.params.read_text(encoding="utf-8"))
    res = {"script": "fitgraph_knhanes_popfit_v2.py", "version": PF2_VERSION, "D_RT": d_rt(frames, a.min_cell),
           "D_W": d_w(frames, params, a.min_cell)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"D_RT_adopt": res["D_RT"]["adopt"], "D_W_adopt": res["D_W"]["adopt"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
