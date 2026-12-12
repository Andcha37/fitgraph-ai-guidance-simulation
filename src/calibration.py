"""FG-P3-003 calibration toolkit: weighted least squares, multistart, Jacobian/SVD identifiability, profiles.

Objective  L(theta) = sum_k r_k(theta)^T W_k r_k(theta),  r_k = model_k(theta) - observed_k,  W_k = Sigma_k^{-1}.
Implemented as least_squares on whitened residuals W_k^{1/2} r_k (so cost = L/2, scipy convention).
Each sub-model is fitted on its own identifiable parameters first; a successful optimisation is never taken as
evidence of identifiability (K2 rules below decide that).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class Target:
    study: str
    label: str
    value: float
    se: float                 # observation SE used in W_k (1/se^2)
    evidence: str             # 'full_text' | 'abstract' | 'derived'
    role: str = "train"       # 'train' | 'validate'


def whitened(model, targets: list[Target]):
    def f(theta):
        pred = np.array([model(theta, t) for t in targets])
        obs = np.array([t.value for t in targets])
        se = np.array([t.se for t in targets])
        return (pred - obs) / se
    return f


def multistart(fun, lo, hi, n=20, seed=0, x_scale="jac"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    rng = np.random.default_rng(seed)
    starts = lo + (hi - lo) * rng.random((n, len(lo)))
    fits = []
    for s in starts:
        r = least_squares(fun, s, bounds=(lo, hi), x_scale=x_scale, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        fits.append(r)
    best = min(fits, key=lambda r: r.cost)
    costs = np.array([r.cost for r in fits])
    return best, dict(costs=costs.tolist(), share_at_best=float(np.mean(costs - best.cost < 1e-8)),
                      spread_of_solutions=np.ptp(np.array([r.x for r in fits]), axis=0).tolist())


def identifiability(J: np.ndarray, rank_tol: float = 1e-8, cond_max: float = 1e8) -> dict:
    s = np.linalg.svd(J, compute_uv=False)
    if len(s) < J.shape[1]:                       # fewer residuals than parameters: missing directions are zeros
        s = np.concatenate([s, np.zeros(J.shape[1] - len(s))])
    smax = s[0] if len(s) else 0.0
    rank = int(np.sum(s / smax > rank_tol)) if smax > 0 else 0
    cond = float(s[0] / s[-1]) if len(s) and s[-1] > 0 else float("inf")
    JTJ = J.T @ J
    out = dict(singular_values=s.tolist(), rank=rank, n_params=J.shape[1], cond=cond)
    if rank == J.shape[1] and np.isfinite(cond):
        C = np.linalg.inv(JTJ)
        d = np.sqrt(np.diag(C))
        out["se_linearised"] = d.tolist()
        out["corr"] = (C / np.outer(d, d)).tolist()
    else:
        out["se_linearised"] = None
        out["corr"] = None
    out["locally_identified"] = rank == J.shape[1] and cond <= cond_max
    return out


def profile(fun, best_x, i, grid, lo, hi):
    """Profile cost over parameter i (others re-optimised). Returns grid, cost, and the K2 flatness verdict."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    costs = []
    x = np.array(best_x, float)
    others = [j for j in range(len(x)) if j != i]
    for v in grid:
        if not others:
            costs.append(float(0.5 * np.sum(fun(np.array([v])) ** 2)))
            continue

        def g(z, v=v):
            full = np.empty(len(x))
            full[i] = v
            full[others] = z
            return fun(full)
        r = least_squares(g, np.clip(x[others], lo[others], hi[others]), bounds=(lo[others], hi[others]),
                          xtol=1e-14, ftol=1e-14, gtol=1e-14)
        costs.append(float(r.cost))
    costs = np.array(costs)
    rise = float(costs.max() - costs.min())   # cost = chi2/2, so 1.92 = 3.84/2
    return dict(grid=list(map(float, grid)), cost=costs.tolist(), max_rise=rise, flat=rise < 1.92)


def fit_report(model, targets, names, lo, hi, n_starts=20, seed=0, profile_points=25):
    fun = whitened(model, [t for t in targets if t.role == "train"])
    best, ms = multistart(fun, lo, hi, n_starts, seed)
    ident = identifiability(best.jac)
    profs = {}
    for i, nm in enumerate(names):
        grid = np.linspace(lo[i], hi[i], profile_points)
        profs[nm] = profile(fun, best.x, i, grid, lo, hi)
    identified = ident["locally_identified"] and not any(p["flat"] for p in profs.values())
    val = [dict(study=t.study, label=t.label, obs=t.value, pred=float(model(best.x, t)), z=float((model(best.x, t) - t.value) / t.se))
           for t in targets if t.role == "validate"]
    return dict(params=dict(zip(names, map(float, best.x))), cost=float(best.cost), multistart=ms,
                identifiability=ident, profiles=profs, identified=identified, validation=val,
                n_train_targets=sum(t.role == "train" for t in targets))
