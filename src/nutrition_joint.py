"""FitGraph research — FG-P2-003-3 Workstream B: joint daily macronutrient model (fit + generation, numpy only).

Variables (one 24-h recall day, KNHANES): E = N_EN (kcal), C = N_CHO (g), P = N_PROT (g), F = N_FAT (g).
E_macro = 4C + 4P + 9F; q = (4C, 4P, 9F)/E_macro; Delta = E - E_macro (alcohol, conversion factors; NOT forced 0).

N1 (compositional): per sex, y = (log E_macro, log(qC/qF), log(qP/qF), Delta/E_macro) ~ X = [1, age, age^2, log W]
   with joint residuals: 'mvn' (multivariate normal) or 'emp' (Gaussian copula of normal-scored residuals with
   empirical residual quantiles, linear tails). Back-transform keeps q > 0, sum q = 1, E_macro = 4C+4P+9F exactly.
N2 (marginal + copula): per sex, log E, log C, log P, log F ~ X with empirical residual quantiles and a Gaussian
   copula of their normal scores. E and the macros are drawn jointly, so Delta is implied, not modelled.
Zero policy Z0: person-days with C, P or F equal to 0 are excluded from the composition fit (share reported);
   no small constants are added. Generated values are always > 0.
Single-day draws: they describe one recall day, not usual intake (no within-person variance is identified).
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

NJ_VERSION = "0.1.0"
_ND = NormalDist()
QGRID = np.round(np.linspace(0.01, 0.99, 99), 2)
_inv = np.vectorize(_ND.inv_cdf)
_cdf = np.vectorize(_ND.cdf)


def design(age, w) -> np.ndarray:
    age, w = np.asarray(age, float), np.asarray(w, float)
    return np.column_stack([np.ones(len(age)), age, age ** 2, np.log(w)])


def wls(X, Y, w):
    W = w / w.sum()
    B = np.linalg.solve((X.T * W) @ X, (X.T * W) @ Y)
    return B, Y - X @ B


def wquant(y, w, qs):
    o = np.argsort(y)
    y, w = np.asarray(y, float)[o], np.asarray(w, float)[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, y)


def normal_scores(r, w):
    o = np.argsort(r)
    cw = np.empty(len(r))
    cw[o] = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return _inv(np.clip(cw, 1e-6, 1 - 1e-6))


def wcorr(Z, w):
    W = w / w.sum()
    m = W @ Z
    C = ((Z - m).T * W) @ (Z - m)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def composition(E, C, P, F):
    E, C, P, F = (np.asarray(v, float) for v in (E, C, P, F))
    em = 4 * C + 4 * P + 9 * F
    return {"E_macro": em, "qC": 4 * C / em, "qP": 4 * P / em, "qF": 9 * F / em, "delta": E - em, "delta_ratio": (E - em) / em}


def _fit_resid_model(R, w):
    """Empirical residual quantiles per column + normal-score copula correlation."""
    qs = np.column_stack([wquant(R[:, j], w, QGRID) for j in range(R.shape[1])])
    Z = np.column_stack([normal_scores(R[:, j], w) for j in range(R.shape[1])])
    return {"q_grid": QGRID.tolist(), "resid_q": qs.T.tolist(), "copula_corr": wcorr(Z, w).tolist(),
            "resid_cov": (((R - (w / w.sum()) @ R).T * (w / w.sum())) @ (R - (w / w.sum()) @ R)).tolist()}


def fit(d: pd.DataFrame, wcol: str = "wt_tot") -> dict:
    """d: sex, age, HE_wt, E, C, P, F, weight. Returns aggregate parameters (no rows)."""
    out = {"version": NJ_VERSION, "by_sex": {}, "zero_policy": "Z0: zero C/P/F person-days excluded from the fit"}
    for s in (1, 2):
        x = d[(d.sex == s)]
        pos = (x.C > 0) & (x.P > 0) & (x.F > 0) & (x.E > 0)
        z = x[pos]
        w = z[wcol].to_numpy(float)
        X = design(z.age, z.HE_wt)
        c = composition(z.E, z.C, z.P, z.F)
        Y1 = np.column_stack([np.log(c["E_macro"]), np.log(c["qC"] / c["qF"]), np.log(c["qP"] / c["qF"]), c["delta_ratio"]])
        B1, R1 = wls(X, Y1, w)
        Y2 = np.log(z[["E", "C", "P", "F"]].to_numpy(float))
        B2, R2 = wls(X, Y2, w)
        out["by_sex"][str(s)] = {"n_fit": int(len(z)), "zero_share_excluded": float(1 - pos.mean()),
                                 "N1": {"y": ["logEmacro", "alr_C_F", "alr_P_F", "delta_ratio"], "coef": B1.tolist(), **_fit_resid_model(R1, w)},
                                 "N2": {"y": ["logE", "logC", "logP", "logF"], "coef": B2.tolist(), **_fit_resid_model(R2, w)}}
    return out


def _resid_draw(m: dict, n: int, rng, kind: str) -> np.ndarray:
    k = len(m["resid_q"])
    if kind == "mvn":
        return rng.multivariate_normal(np.zeros(k), np.array(m["resid_cov"]), n)
    L = np.linalg.cholesky(np.array(m["copula_corr"]))
    z = rng.standard_normal((n, k)) @ L.T
    u = _cdf(z)
    q = np.array(m["q_grid"])
    out = np.empty((n, k))
    for j in range(k):
        rq = np.array(m["resid_q"][j])
        lo_s = (rq[1] - rq[0]) / (q[1] - q[0])
        hi_s = (rq[-1] - rq[-2]) / (q[-1] - q[-2])
        v = np.interp(u[:, j], q, rq)
        v = np.where(u[:, j] < q[0], rq[0] + lo_s * (u[:, j] - q[0]), v)
        v = np.where(u[:, j] > q[-1], rq[-1] + hi_s * (u[:, j] - q[-1]), v)
        out[:, j] = v
    return out


def generate(params: dict, sex, age, w, rng: np.random.Generator, model: str = "N1", resid: str = "emp",
             max_draws: int = 1000) -> pd.DataFrame:
    """Single-day E, C, P, F for each person. N1 keeps E_macro = 4C+4P+9F exactly; E = E_macro (1 + delta_ratio) > 0."""
    if model not in ("N1", "N2") or resid not in ("emp", "mvn"):
        raise ValueError(f"unknown model/resid {model}/{resid}")
    sex, age, w = np.asarray(sex), np.asarray(age, float), np.asarray(w, float)
    n = len(sex)
    E, C, P, F = (np.full(n, np.nan) for _ in range(4))
    redraws = 0
    for s in (1, 2):
        idx = np.where(sex == s)[0]
        if not len(idx):
            continue
        m = params["by_sex"][str(s)][model]
        B = np.array(m["coef"])
        pending, tries = idx.copy(), 0
        while len(pending):
            tries += 1
            if tries > max_draws:
                raise RuntimeError("nutrition redraw cap reached")
            X = design(age[pending], w[pending])
            Y = X @ B + _resid_draw(m, len(pending), rng, resid)
            if model == "N1":
                em = np.exp(Y[:, 0])
                a1, a2 = np.exp(Y[:, 1]), np.exp(Y[:, 2])
                qF = 1.0 / (1.0 + a1 + a2)
                qC, qP = a1 * qF, a2 * qF
                c_, p_, f_ = qC * em / 4, qP * em / 4, qF * em / 9
                e_ = em * (1 + Y[:, 3])
            elif model == "N2":
                e_, c_, p_, f_ = (np.exp(Y[:, j]) for j in range(4))
            else:
                raise ValueError(model)
            ok = (e_ > 0) & (c_ > 0) & (p_ > 0) & (f_ > 0) & np.isfinite(e_)
            E[pending[ok]], C[pending[ok]], P[pending[ok]], F[pending[ok]] = e_[ok], c_[ok], p_[ok], f_[ok]
            redraws += int((~ok).sum())
            pending = pending[~ok]
    em = 4 * C + 4 * P + 9 * F
    out = pd.DataFrame({"N_EN_singleday": E, "N_CHO_singleday": C, "N_PROT_singleday": P, "N_FAT_singleday": F,
                        "N_Emacro_singleday": em, "N_share_C": 4 * C / em, "N_share_P": 4 * P / em, "N_share_F": 9 * F / em,
                        "N_energy_discrepancy": E - em})
    out.attrs["redraws"] = redraws
    return out


def summary_stats(df: pd.DataFrame, w=None, cols=("E", "C", "P", "F", "P_per_kg", "sC", "sP", "sF")) -> dict:
    w = np.ones(len(df)) if w is None else np.asarray(w, float)
    out = {}
    for c in cols:
        v = df[c].to_numpy(float)
        out[c] = {"mean": float(np.average(v, weights=w)), **{f"p{int(q * 100)}": float(x) for q, x in zip((.25, .5, .75, .9), wquant(v, w, [.25, .5, .75, .9]))}}
    Z = df[["E", "C", "P", "F"]].to_numpy(float)
    out["pearson"] = wcorr(Z, w).tolist()
    out["spearman"] = wcorr(np.column_stack([_rank(Z[:, j], w) for j in range(4)]), w).tolist()
    return out


def _rank(v, w):
    o = np.argsort(v)
    r = np.empty(len(v))
    r[o] = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return r


def to_eval_frame(E, C, P, F, W) -> pd.DataFrame:
    c = composition(E, C, P, F)
    return pd.DataFrame({"E": E, "C": C, "P": P, "F": F, "P_per_kg": np.asarray(P, float) / np.asarray(W, float),
                         "sC": c["qC"], "sP": c["qP"], "sF": c["qF"]})


def compare(obs: dict, gen: dict, tol_rel: float = 0.15, tol_corr: float = 0.10) -> dict:
    """Check N-cell (relative errors) and N-corr (absolute errors) for one cell."""
    rows, ok = {}, True
    for c, st in obs.items():
        if c in ("pearson", "spearman"):
            continue
        e = {k: abs(gen[c][k] - v) / abs(v) for k, v in st.items() if v}
        rows[c] = {k: round(x, 4) for k, x in e.items()}
        ok &= all(x <= tol_rel for x in e.values())
    corr = {}
    for k in ("pearson", "spearman"):
        d = np.abs(np.array(gen[k]) - np.array(obs[k]))
        corr[k] = float(d.max())
        ok &= corr[k] <= tol_corr
    return {"rel_err": rows, "max_abs_corr_err": corr, "pass": bool(ok)}


# ---------------------------------------------------------------- FG-P4-003 (F2): usual composition vs within-person noise
def usual_composition(params: dict, single: pd.DataFrame, sex, age, w, rng: np.random.Generator, vr: dict) -> pd.DataFrame:
    """Split each person's single-day N1 draw into a usual (habitual) composition and within-person daily SDs.

    For each N1 component k in (log E_macro, alr_C_F, alr_P_F) with total residual variance s2 (resid_cov diagonal, one
    recall day = between + within) and within:between ratio R (vr[sex] = (R_E, R_alrC, R_alrP)):
        sigma_b^2 = s2/(1+R),  sigma_w^2 = s2 R/(1+R)
        usual residual | observed residual r  ~  N(r/(1+R), sigma_b^2 R/(1+R))      (normal conditional)
    so the between-person spread of the usual residual equals sigma_b^2 and a single day is never taken as habitual.
    Within-person daily noise of the components is independent (the within covariance is not identified).
    Output shares are the usual composition q = (qC, qP, qF); energy level itself comes from the energy-balance model."""
    sex, age, w = np.asarray(sex), np.asarray(age, float), np.asarray(w, float)
    n = len(sex)
    out = {k: np.full(n, np.nan) for k in ("N_usual_share_C", "N_usual_share_P", "N_usual_share_F", "N_w_sd_logE", "N_w_sd_alrC", "N_w_sd_alrP")}
    C, P, F = (single[c].to_numpy(float) for c in ("N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday"))
    comp = composition(C * 4 + P * 4 + F * 9, C, P, F)
    y_obs = np.column_stack([np.log(comp["E_macro"]), np.log(comp["qC"] / comp["qF"]), np.log(comp["qP"] / comp["qF"])])
    for s in (1, 2):
        idx = np.where(sex == s)[0]
        if not len(idx):
            continue
        m = params["by_sex"][str(s)]["N1"]
        B = np.array(m["coef"])[:, :3]
        s2 = np.diag(np.array(m["resid_cov"]))[:3]
        R = np.asarray(vr["M" if s == 1 else "F"], float)
        mu = design(age[idx], w[idx]) @ B
        r = y_obs[idx] - mu
        sb2 = s2 / (1 + R)
        u = mu + r / (1 + R) + np.sqrt(sb2 * R / (1 + R)) * rng.standard_normal((len(idx), 3))
        a1, a2 = np.exp(u[:, 1]), np.exp(u[:, 2])
        qF = 1.0 / (1.0 + a1 + a2)
        out["N_usual_share_C"][idx], out["N_usual_share_P"][idx], out["N_usual_share_F"][idx] = a1 * qF, a2 * qF, qF
        sw = np.sqrt(s2 * R / (1 + R))
        out["N_w_sd_logE"][idx], out["N_w_sd_alrC"][idx], out["N_w_sd_alrP"][idx] = sw
    return pd.DataFrame(out)


def demo_params(seed: int = 7) -> dict:
    """SYNTHETIC N1/N2 fixture (made-up person-days, no survey data) so the offline pilot can exercise the nutrition path."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, e0 in ((1, 2400.0), (2, 1800.0)):
        n = 3000
        age = rng.uniform(18, 64, n)
        wt = np.exp(rng.normal(np.log(74 if s == 1 else 58), 0.15, n))
        E = e0 * np.exp(rng.normal(0, 0.38, n)) * (wt / (74 if s == 1 else 58)) ** 0.3
        q = rng.dirichlet([55, 16, 29], n)
        rows.append(pd.DataFrame(dict(sex=s, age=age, HE_wt=wt, E=E, C=q[:, 0] * E / 4, P=q[:, 1] * E / 4, F=q[:, 2] * E / 9, wt_tot=1.0)))
    p = fit(pd.concat(rows, ignore_index=True))
    p["fixture"] = "synthetic demo, not KNHANES"
    return p
