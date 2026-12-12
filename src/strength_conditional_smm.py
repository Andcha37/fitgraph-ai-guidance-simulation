"""FitGraph research — FG-P2-003-3 Workstream A: SMM as a direct conditional input to latent e1RM.

B0  reference: strength_model_v2 Q_T1, AGE_NEAREST, lambda=0.75, rho=0 (003-1/2), SMM not used.
B2  SMM-conditional latent score (keeps the Q_j marginals given sex, age, W):
      A_M = Phi^-1( F_hat( log M - mu_hat_M(sex, age, W) ) )
      z | M = r * A_M + L e,   L L^T = R_lambda - r r^T,   S_j = Q_j(Phi(z_j) | sex, age, W)
    mu_hat_M and the empirical residual CDF F_hat are estimated per sex from an independent reference draw of
    the same generator (base population + provisional SMM), so the score is conditional on (sex, age, W) and
    the SMM size implied by body weight is not counted twice.
    r is an engineering exploration value (0, 0.2, 0.4 per lift); it is NOT a Korean estimate and is not
    calibrated to co-observed SMM-strength data (none was found: docs/evidence_registry_FG-P2-003.md section 6).
B1  log S_j = m_j(G,A,W) + beta_j [log M - mu_M(G,A,W)] + eps_j: interface only. beta has no empirical basis
    yet, so `b1_shift` refuses to run without an explicitly supplied beta and the status stays NOT_EVALUATED.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

import strength_model_v2 as s2

CS_VERSION = "0.1.0"
R_SCENARIOS = {"B0": (0.0, 0.0, 0.0), "B2_r0.2": (0.2, 0.2, 0.2), "B2_r0.4": (0.4, 0.4, 0.4)}
_ND = NormalDist()
_GRID = np.linspace(0.0005, 0.9995, 1999)


def _design(df: pd.DataFrame) -> np.ndarray:
    a = df.age.to_numpy(float)
    return np.column_stack([np.ones(len(df)), a, a ** 2, np.log(df.HE_wt.to_numpy(float))])


def fit_smm_conditional(ref: pd.DataFrame, smm_col: str = "SMM_est_provisional_kg") -> dict:
    """Per sex: OLS of log SMM on [1, age, age^2, log W] and the empirical residual quantiles (aggregate only)."""
    out = {"version": CS_VERSION, "smm_col": smm_col, "design": ["const", "age", "age2", "logW"], "by_sex": {}}
    for s in (1, 2):
        d = ref[(ref.sex == s) & ref[smm_col].notna()]
        X, y = _design(d), np.log(d[smm_col].to_numpy(float))
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        out["by_sex"][str(s)] = {"coef": b.tolist(), "resid_q_grid": _GRID.tolist(), "resid_q": np.quantile(res, _GRID).tolist(),
                                 "resid_sd": float(res.std()), "n_ref": int(len(d))}
    return out


def smm_score(pop: pd.DataFrame, cm: dict) -> np.ndarray:
    """A_M = Phi^-1(F_hat(log M - mu_hat)); NaN where SMM is missing."""
    A = np.full(len(pop), np.nan)
    col = cm["smm_col"]
    for s in (1, 2):
        m = (pop.sex == s).to_numpy() & pop[col].notna().to_numpy()
        if not m.any():
            continue
        p = cm["by_sex"][str(s)]
        res = np.log(pop.loc[m, col].to_numpy(float)) - _design(pop[m]) @ np.array(p["coef"])
        u = np.interp(res, p["resid_q"], p["resid_q_grid"], left=_GRID[0], right=_GRID[-1])
        A[m] = [_ND.inv_cdf(v) for v in u]
    return A


def add_strength_smm(pop: pd.DataFrame, sp2: dict, seed, cm: dict | None, scenario: str = "B0",
                     model: str = "Q_T1", lam: float = 0.75, age_scen: str = "AGE_NEAREST") -> tuple[pd.DataFrame, dict]:
    r = np.array(R_SCENARIOS[scenario], float)
    if np.any(r != 0):
        if cm is None:
            raise ValueError("B2 needs a fitted SMM conditional model")
        A = smm_score(pop, cm)
        if np.isnan(A).any():
            raise ValueError("B2 needs SMM for every person (provisional or verified); missing SMM found")
        out, meta = s2.add_strength_v2(pop, sp2, seed, model, lam, age_scen, rho=r, body_score=A)
        out["strength_smm_score"] = np.round(A, 4)
    else:
        out, meta = s2.add_strength_v2(pop, sp2, seed, model, lam, age_scen)
        out["strength_smm_score"] = np.nan
    out["strength_dependence"] = scenario
    if "smm_scenario" in pop:
        out["strength_smm_input"] = (pop["smm_scenario"].astype(str) + "|" + pop.get("smm_validation", pd.Series("", index=pop.index)).astype(str)
                                     if np.any(r != 0) else "not_used")
    meta = {**meta, "dependence": scenario, "r": r.tolist(),
            "status": "B0 reference" if not np.any(r != 0) else "EXPLORATORY: SMM-conditional latent score, r not calibrated"}
    return out, meta


def b1_shift(log_m: np.ndarray, mu_m: np.ndarray, beta: float | None) -> np.ndarray:
    """B1 additive log shift beta*(log M - mu_M). Refuses without an explicit beta (no empirical basis yet)."""
    if beta is None:
        raise ValueError("B1 beta_M has no empirical basis (NOT_EVALUATED); supply an explicit scenario value")
    return beta * (np.asarray(log_m, float) - np.asarray(mu_m, float))


def conditional_effect(sp2: dict, sex: int, age: float, bw: float, scenario: str, n: int = 20000, seed: int = 7,
                       a_values=(-1.5, 0.0, 1.5), model: str = "Q_T1", lam: float = 0.75) -> dict:
    """Fix sex/age/W and the exogenous draws e; vary the SMM score A_M. Returns median e1RM per lift and A_M
    (no truncation, so the comparison is exact; bounds are tested elsewhere)."""
    r = np.array(R_SCENARIOS[scenario], float)
    R = s2.corr_lambda(sp2, sex, lam)
    L = s2.body_corr_factor(R, r) if np.any(r != 0) else np.linalg.cholesky(R)
    e = np.random.default_rng(seed).standard_normal((n, 3)) @ L.T
    g = {l: s2.age_g(sp2["marginals"]["lifts"][l][str(sex)], np.array([age]), "AGE_NEAREST")[0][0] for l in s2.LIFTS}
    out = {}
    for a in a_values:
        z = e + a * r[None, :]
        out[str(a)] = {l: float(np.median(np.exp(s2.log_e1rm(sp2, model, l, sex, np.full(n, bw), z[:, j], np.full(n, g[l]))[0])))
                       for j, l in enumerate(s2.LIFTS)}
    return out
