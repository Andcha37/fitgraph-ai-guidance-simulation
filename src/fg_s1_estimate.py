"""FG-RESET-001 pre-main step 1 (S1) estimation (docs/fg_reset_001_s1_prereg.md). Output: calibration/fg_s1_estimates.json.

  S1-1/2  Theobald plan revision on the planned frequency: (psi_A, theta_up, theta_down) on the direct RT contrasts
          (Suzuki own plan, Gavanda prescribed) under each study's condition; profile chi2, Jacobian rank; pre-registered
          constraint from Theobald's success / failure subgroups if theta_up, theta_down are not separately identified
  S1-5    CALERIE (Dorling 2020) interval means -> J(t) shape (GLS with repeated-measures covariance, profile + bootstrap);
          SMART (FB - PDA) and SMARTER (SMD transfer) -> size kappa of the Guidance increment J_E,G(t) = kappa s(t)
Literature values and the unrestricted demo population only.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import fg_r3_estimate as r3  # noqa: E402
import fg_r5_estimate as e5  # noqa: E402
import fg_r5r_estimate as e5r  # noqa: E402
import fg_reset_engine as fe  # noqa: E402

OUT = fe.S1_EST
Z = 1.959964
CHI1 = Z ** 2
N_MC = 300

# ------------------------------------------------------------------ sources (read 2026-12-09)
# Theobald, Lin, Sakaki, Murayama & Brod 2025 Educ Psychol doi 10.1080/00461520.2025.2533232; OSF 5bvmd effectsizes.xlsx
# (sheet 'es'; columns N, r, succ = r after success, fail = r after failure, all = both). (author year, esID, N, r, group)
THEOBALD_ES = [
    ("Theobald et al. 2021", 6, 344, 0.2685, "fail"), ("Chong & Park 2017", 9, 51, 0.31, "fail"), ("Chong & Park 2017", 10, 90, 0.33, "fail"),
    ("Elicker et al. 2010", 12, 162, 0.16, "succ"), ("Elicker et al. 2010", 13, 162, 0.24, "succ"), ("Radosevich et al. 2004", 14, 132, 0.51, "all"),
    ("Donovan & Williams 2003", 17, 100, 0.6086, "all"), ("Donovan & Williams 2003", 18, 100, 0.7752, "all"),
    ("Donovan et al. 2018", 19, 462, 0.5008, "all"), ("Donovan et al. 2018", 20, 462, 0.6674, "all"),
    ("Wang & Mukhopadhyay 2012", 21, 100, 0.79, "succ"), ("Wang & Mukhopadhyay 2012", 22, 100, 0.51, "fail"),
    ("Wang & Mukhopadhyay 2012", 43, 112, 0.14, "all"), ("Wang & Mukhopadhyay 2012", 44, 42, 0.45, "all"),
    ("Donovan & Hafsteinsson 2006", 23, 139, 0.70, "succ"), ("Williams et al. 2000", 24, 25, 0.25, "fail"),
    ("Waung et al. 1995", 25, 228, 0.442, "all"), ("Nicklin & Williams 2011", 26, 297, 0.79, "all"), ("Nicklin & Williams 2011", 27, 297, 0.73, "all"),
    ("Steisel & Cohen 1951", 28, 40, 0.69, "fail"), ("Steisel & Cohen 1951", 29, 40, 0.59, "fail"), ("Boren 2011", 30, 121, 0.462, "all"),
    ("Boren 2011", 31, 50, 0.598, "all"), ("Boren 2011", 32, 50, 0.555, "all"), ("Ilies 2004", 38, 493, 0.08, "all"), ("Ilies 2004", 39, 493, 0.10, "all"),
    ("Brink 2021", 40, 127, 0.51, "all"), ("Locke et al. 1970", 41, 20, 0.83, "all"), ("Scherbaum & Vancouver 2010", 42, 49, 0.37, "succ"),
]
DORLING = dict(src="Dorling 2020 Eur J Clin Nutr 74:1210 (PMC7415503) section 3.2; CR group n = 143; intake-balance (DLW) %CR, mean (SEM)",
               intervals=[(0.0, 6.0), (6.0, 12.0), (12.0, 18.0), (18.0, 24.0)], cr=[19.5, 10.8, 8.7, 8.0], sem=[0.8, 0.7, 0.8, 0.9],
               overall=(11.7, 0.7), target=25.0)
RAVUSSIN_AL = dict(src="Ravussin 2015 (PMC4841173) ad libitum %CR", m0_12=(1.3, 1.1), m12_24=(0.4, 1.1))
PHYS_CAN = dict(src="Brooke 2022 (PMC9375909) Phys-Can HI arm: performed / prescribed weight and sets x reps > 80 % for almost all; "
                    "attendance ~52 % (Mazzoni 2020)", J_content_scenario=0.80, status="transfer scenario (execution of a prescription, not adoption of a change)")


# ------------------------------------------------------------------ Theobald subgroups
def dl_pool(rows):
    z = np.array([math.atanh(r) for *_, r, _ in rows])
    v = np.array([1.0 / (n - 3) for _, _, n, _, _ in rows])
    w = 1 / v
    zf = (w * z).sum() / w.sum()
    Q = float((w * (z - zf) ** 2).sum())
    k = len(rows)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    zr = float((ws * z).sum() / ws.sum())
    se = float(1 / math.sqrt(ws.sum()))
    return dict(k=k, z=zr, se=se, r=math.tanh(zr), ci_r=(math.tanh(zr - Z * se), math.tanh(zr + Z * se)), tau2=tau2, Q=Q)


def theobald_subgroups():
    g = {k: dl_pool([x for x in THEOBALD_ES if x[4] == k]) for k in ("succ", "fail", "all")}
    zd = (g["succ"]["z"] - g["fail"]["z"]) / math.sqrt(g["succ"]["se"] ** 2 + g["fail"]["se"] ** 2)
    sym = abs(zd) < Z
    return dict(groups=g, z_diff=zd, symmetric=sym, ratio_fail_succ=g["fail"]["r"] / g["succ"]["r"],
                constraint="theta_down = theta_up" if sym else "theta_down = theta_up * r_fail / r_succ",
                note="DerSimonian-Laird on Fisher z per subgroup; several effect sizes per study treated as independent (the authors' "
                     "multilevel model not reproduced); r = discrepancy -> revision size, used only for the direction symmetry rule")


# ------------------------------------------------------------------ study-condition Monte Carlo with plan revision
def person_means(psi, tu, td, weeks, prescribed=None, n=N_MC):
    """Executed sessions / week over weeks 1..weeks-1 per person. psi None = condition 0. Rule 'revision' (S1-1): the planned
    frequency n_w is revised each week from the Analytics value (off under a prescribed programme), then the effort response."""
    people, bp = r3.mc_traits(n, {})
    p = bv.BehaviourParamsV2(psi_A=psi or 0.0, pi_A_rule="revision", theta_up=tu, theta_down=td)
    out = []
    for tr, crn in people:
        if prescribed:
            tr = dataclasses.replace(tr, n_plan_mean=float(prescribed))
        n_std, hist, tot = tr.n_plan_mean, [], 0
        for week in range(weeks):
            I = None
            if psi is not None and week > 0:
                s4 = sum(1 for d in hist if d >= week * 7 - 28) / max(1, min(4, week))
                I = dict(status="valid", sessions_4wk_mean=s4, sleep_mean_h=None)
                if not prescribed:
                    n_std = bv.revise_standard(n_std, I, crn, week, p)
            tr_w = tr if n_std == tr.n_plan_mean else dataclasses.replace(tr, n_plan_mean=n_std)
            pb = bv.base_plan(tr_w, week, crn, bp)
            if prescribed:
                pb = dataclasses.replace(pb, train_days=[0, 2, 4][:prescribed] if prescribed <= 3 else list(range(prescribed)))
            plan = bv.self_plan(pb, I, tr_w, week, crn, p) if I is not None else pb
            pe = bv.p_exec_week(tr, plan)
            ex = [week * 7 + d for d in plan.train_days if crn.u("exec", week * 7 + d) < pe]
            hist.extend(ex)
            if week > 0:
                tot += len(ex)
        out.append(tot / (weeks - 1))
    return np.array(out)


_C: dict = {}


def pm(*a, **k):
    key = (a, tuple(sorted(k.items())))
    if key not in _C:
        _C[key] = person_means(*a, **k)
    return _C[key]


def m_suzuki(psi, tu, td):
    return float(pm(psi, tu, td, 12).mean() - pm(None, 0.0, 0.0, 12).mean())


def m_gavanda(psi):
    return float(pm(psi, 0.0, 0.0, 10, prescribed=3).mean() - pm(None, 0.0, 0.0, 10, prescribed=3).mean())


def revision_fit(obs) -> dict:
    d = obs["direct_sessions"]
    (ys, ss), (yg, sg) = d["suzuki"], d["gavanda"]
    G = [round(x, 1) for x in np.arange(0.0, 1.0001, 0.1)]
    chi = {}
    for p in G:
        cg = ((m_gavanda(p) - yg) / sg) ** 2
        for tu in G:
            for td in G:
                chi[(p, tu, td)] = ((m_suzuki(p, tu, td) - ys) / ss) ** 2 + cg
    best = min(chi, key=chi.get)
    prof = {}
    for i, name in enumerate(("psi_A", "theta_up", "theta_down")):
        pr = {v: min(c for k, c in chi.items() if k[i] == v) for v in G}
        ok = [v for v in G if pr[v] <= chi[best] + CHI1]
        prof[name] = dict(profile=pr, set=(min(ok), max(ok)), identified=not (min(ok) == G[0] and max(ok) == G[-1]))
    # Jacobian at the optimum (forward / backward difference, step 0.1 inside [0, 1])
    def mvec(q):
        return np.array([m_suzuki(*q), m_gavanda(q[0])])
    Jm = np.zeros((2, 3))
    for j in range(3):
        h = 0.1 if best[j] + 0.1 <= 1.0001 else -0.1
        q = list(best)
        q[j] = round(q[j] + h, 1)
        Jm[:, j] = (mvec(q) - mvec(best)) / h
    W = np.diag([1 / ss, 1 / sg])
    sv = np.linalg.svd(W @ Jm, compute_uv=False)
    in_set = [k for k, c in chi.items() if c <= chi[best] + CHI1]
    corners = dict(min_up=min(in_set, key=lambda k: (k[1], -k[2])), max_up=max(in_set, key=lambda k: (k[1], -k[2])),
                   min_down=min(in_set, key=lambda k: (k[2], k[1])), max_down=max(in_set, key=lambda k: (k[2], -k[1])))
    return dict(best=dict(psi_A=best[0], theta_up=best[1], theta_down=best[2], chi2=chi[best],
                          fitted=dict(suzuki=m_suzuki(*best), gavanda=m_gavanda(best[0]))),
                profiles=prof, jacobian=Jm.tolist(), weighted_singular_values=sv.tolist(), rank_rel_tol_1e3=int((sv > 1e-3 * sv[0]).sum()),
                n_params=3, n_obs=2, delta_set_size=len(in_set), delta_set_corners={k: list(v) for k, v in corners.items()},
                chi2_grid={f"{k[0]:.1f},{k[1]:.1f},{k[2]:.1f}": v for k, v in chi.items()})


def constrained_fit(obs, ratio) -> dict:
    d = obs["direct_sessions"]
    (ys, ss), (yg, sg) = d["suzuki"], d["gavanda"]
    G = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]
    chi = {}
    for p in G:
        cg = ((m_gavanda(p) - yg) / sg) ** 2
        for th in G:
            chi[(p, th)] = ((m_suzuki(p, th, round(min(1.0, th * ratio), 4)) - ys) / ss) ** 2 + cg
    best = min(chi, key=chi.get)
    prof = {}
    for i, name in enumerate(("psi_A", "theta")):
        pr = {v: min(c for k, c in chi.items() if k[i] == v) for v in G}
        ok = [v for v in G if pr[v] <= chi[best] + CHI1]
        prof[name] = dict(set=(min(ok), max(ok)), identified=not (min(ok) == G[0] and max(ok) == G[-1]), profile={str(k): v for k, v in pr.items()})
    th = best[1]
    Jm = np.zeros((2, 2))
    for j in range(2):
        q = list(best)
        h = 0.05 if q[j] + 0.05 <= 1.0001 else -0.05
        q[j] = round(q[j] + h, 2)
        Jm[:, j] = (np.array([m_suzuki(q[0], q[1], round(min(1.0, q[1] * ratio), 4)), m_gavanda(q[0])])
                    - np.array([m_suzuki(best[0], th, round(min(1.0, th * ratio), 4)), m_gavanda(best[0])])) / h
    sv = np.linalg.svd(np.diag([1 / ss, 1 / sg]) @ Jm, compute_uv=False)
    return dict(psi_A=best[0], theta_up=th, theta_down=round(min(1.0, th * ratio), 4), chi2=chi[best], df=0,
                fitted=dict(suzuki=m_suzuki(best[0], th, round(min(1.0, th * ratio), 4)), gavanda=m_gavanda(best[0])),
                observed=dict(suzuki=(ys, ss), gavanda=(yg, sg)), profiles=prof, jacobian=Jm.tolist(), weighted_singular_values=sv.tolist(),
                boundary=[n for n, v in (("psi_A", best[0]), ("theta", th)) if v in (0.0, 1.0)])


# ------------------------------------------------------------------ S1-5 energy
def rho_from_overall(se, overall_se):
    s2, s1 = sum(x * x for x in se), sum(se) ** 2
    return (len(se) ** 2 * overall_se ** 2 - s2) / (s1 - s2)


def _model(theta, iv):
    J0, J_inf, tau = theta
    return np.array([fe.integral_mean(a, b, J0, J_inf, tau) for a, b in iv])


def fit_curve(y, Sigma, iv=DORLING["intervals"], starts=None):
    Si = np.linalg.inv(Sigma)

    def f(u):                   # J0, r = J_inf / J0, tau
        th = (u[0], u[0] * u[1], u[2])
        r = y - _model(th, iv)
        return float(r @ Si @ r)
    best = None
    starts = starts or [(J0, rr, tau) for J0 in (0.6, 0.8, 1.0) for rr in (0.2, 0.4, 0.6) for tau in (2.0, 5.0, 10.0, 20.0)]
    for x0 in starts:
        o = optimize.minimize(f, list(x0), method="L-BFGS-B", bounds=[(1e-6, 1.0), (0.0, 1.0), (0.5, 60.0)])
        if best is None or o.fun < best.fun:
            best = o
    J0, rr, tau = best.x
    return dict(J0=float(J0), J_inf=float(J0 * rr), r_inf=float(rr), tau_m=float(tau), chi2=float(best.fun), df=len(y) - 3,
                fitted=_model((J0, J0 * rr, tau), iv).tolist(), observed=list(map(float, y)),
                boundary=[n for n, v, lo, hi in (("J0", J0, 0, 1), ("r_inf", rr, 0, 1), ("tau", tau, 0.5, 60)) if min(abs(v - lo), abs(v - hi)) < 1e-4])


def profile_ci(y, Sigma, fit, iv=DORLING["intervals"]):
    Si = np.linalg.inv(Sigma)
    out = {}
    specs = dict(J0=np.linspace(0.3, 1.0, 71), J_inf=np.linspace(0.0, 0.6, 61), tau_m=np.concatenate([np.linspace(0.5, 20, 79), np.linspace(21, 60, 40)]))
    for name, grid in specs.items():
        pr = []
        for v in grid:
            def f(u):
                if name == "J0":
                    th = (v, u[0], u[1])
                elif name == "J_inf":
                    th = (u[0], v, u[1])
                else:
                    th = (u[0], u[1], v)
                if th[1] > th[0]:
                    return 1e6
                r = y - _model(th, iv)
                return float(r @ Si @ r)
            x0 = {"J0": [fit["J_inf"], fit["tau_m"]], "J_inf": [max(v, fit["J0"]), fit["tau_m"]], "tau_m": [fit["J0"], min(fit["J_inf"], fit["J0"])]}[name]
            bnd = {"J0": [(0, v), (0.5, 60)], "J_inf": [(v, 1.0), (0.5, 60)], "tau_m": [(0, 1.0), (0, 1.0)]}[name]
            o = optimize.minimize(f, x0, method="L-BFGS-B", bounds=bnd)
            pr.append(o.fun)
        pr = np.array(pr)
        ok = grid[pr <= fit["chi2"] + CHI1]
        out[name] = dict(ci=(float(ok.min()), float(ok.max())) if len(ok) else None, grid_ends=(float(grid[0]), float(grid[-1])))
    return out


def bootstrap(y, Sigma, B=2000, seed=20261209, iv=DORLING["intervals"], ref=None):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(Sigma)
    pars, curves = [], []
    ts = np.arange(0.0, 24.01, 1.0)
    for _ in range(B):
        ys = y + L @ rng.standard_normal(len(y))
        f = fit_curve(ys, Sigma, iv, starts=[(ref["J0"], ref["r_inf"], ref["tau_m"]), (0.8, 0.3, 3.0), (1.0, 0.4, 8.0), (0.7, 0.1, 15.0)])
        pars.append((f["J0"], f["J_inf"], f["tau_m"], f["r_inf"]))
        curves.append([fe.shape_s(t, f["r_inf"], f["tau_m"]) for t in ts])
    P, C = np.array(pars), np.array(curves)
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return dict(B=B, J0=q(P[:, 0]), J_inf=q(P[:, 1]), tau_m=q(P[:, 2]), r_inf=q(P[:, 3]),
                shape_band={str(int(t)): q(C[:, i]) for i, t in enumerate(ts)}, share_J0_at_bound=float((P[:, 0] > 0.999).mean()))


def quad_check(ref) -> float:
    """S1-6 (1): closed-form integral mean vs adaptive quadrature (scipy quad), max |diff| over the four intervals."""
    from scipy import integrate
    f = lambda t: ref["J_inf"] + (ref["J0"] - ref["J_inf"]) * math.exp(-t / ref["tau_m"])
    return max(abs(fe.integral_mean(a, b, ref["J0"], ref["J_inf"], ref["tau_m"]) - integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13)[0] / (b - a))
               for a, b in DORLING["intervals"])


def calerie(B=2000) -> dict:
    D = DORLING
    y = np.array(D["cr"]) / D["target"]
    se = np.array(D["sem"]) / D["target"]
    rho = rho_from_overall(D["sem"], D["overall"][1])
    rho_lo, rho_hi = rho_from_overall(D["sem"], 0.65), rho_from_overall(D["sem"], 0.75)
    S = lambda r: np.outer(se, se) * r + np.diag(se ** 2) * (1 - r)
    ref = fit_curve(y, S(rho))
    out = dict(source=D, y=y.tolist(), se=se.tolist(), rho=dict(value=rho, range=(rho_lo, rho_hi),
               formula="16 SE_overall^2 = sum se^2 + rho ((sum se)^2 - sum se^2); SE_overall 0.7 rounded (0.65-0.75)",
               check_overall_mean=float(np.mean(D["cr"]))), reference=ref, profile=profile_ci(y, S(rho), ref), bootstrap=bootstrap(y, S(rho), B, ref=ref))
    out["sensitivity"] = dict(rho_0=fit_curve(y, S(0.0)), rho_lo=fit_curve(y, S(rho_lo)), rho_hi=fit_curve(y, S(min(rho_hi, 0.95))))
    al = np.array([RAVUSSIN_AL["m0_12"][0]] * 2 + [RAVUSSIN_AL["m12_24"][0]] * 2) / D["target"]
    se_al = np.sqrt(se ** 2 + (np.array([RAVUSSIN_AL["m0_12"][1]] * 2 + [RAVUSSIN_AL["m12_24"][1]] * 2) / D["target"]) ** 2)
    out["sensitivity"]["AL_adjusted"] = fit_curve(y - al, np.outer(se_al, se_al) * rho + np.diag(se_al ** 2) * (1 - rho))
    out["check_integral_mean_vs_quadrature"] = quad_check(ref)
    out["old_R5r_digitised"] = dict(values=[0.728, 0.372, 0.324, 0.292], fit=dict(J0=1.0, J_inf=0.274, tau_m=5.09), src="Ravussin 2015 Fig 2A digitised minus AL")
    return out


def shape_mean(a, b, r_inf, tau):
    return fe.integral_mean(a, b, 1.0, r_inf, tau) / fe.integral_mean(0.0, 6.0, 1.0, r_inf, tau)


def kappa_fit(shape) -> dict:
    S = e5r.SMART_DIRECT
    red = json.load(open(fe.R5R_EST))["nutrition"]["goal_reduction"]
    sdJ = {k: sd / 100 / red for k, (_, sd) in S["energy_pct"].items()}
    nP, nF = S["n"]["PDA"], S["n"]["FB"]
    sd_pool = math.sqrt(((nP - 1) * sdJ["PDA"] ** 2 + (nF - 1) * sdJ["FB"] ** 2) / (nP + nF - 2))
    r5r = json.load(open(fe.R5R_EST))["nutrition"]
    smart = tuple(r5r["tau_G_energy_J"]["value"])
    d, sed = e5.smd(e5.SMARTER["calorie_goal"][0], e5.SMARTER["calorie_goal"][1], *e5.SMARTER["n"])
    smarter = (d * sd_pool, sed * sd_pool)
    a = [shape_mean(0, 6, shape["r_inf"], shape["tau_m"]), shape_mean(0, 12, shape["r_inf"], shape["tau_m"])]
    ys = [smart, smarter]
    w = np.array([1 / s ** 2 for _, s in ys])
    num = sum(wi * ai * yi for wi, ai, (yi, _) in zip(w, a, ys))
    den = sum(wi * ai * ai for wi, ai in zip(w, a))
    k = num / den
    se = 1 / math.sqrt(den)
    smax = fe.shape_s(0.0, shape["r_inf"], shape["tau_m"])
    kmax = 1.0 / smax
    chi = float(sum(((yi - k * ai) / si) ** 2 for (yi, si), ai in zip(ys, a)))
    kc = min(max(k, 0.0), kmax)
    return dict(kappa=kc, kappa_raw=k, se=se, ci=(max(0.0, k - Z * se), min(kmax, k + Z * se)), chi2=chi, df=1, kappa_max=kmax,
                observations=dict(SMART_FB_minus_PDA_6mo=dict(y=smart, model_weight=a[0], src="Burke 2011 Table 2, J units (R5r)"),
                                  SMARTER_SMFB_minus_SM_12mo=dict(y=smarter, smd=(d, sed), model_weight=a[1], sd_J_pool_SMART=sd_pool,
                                                                  src="Burke 2025 Obesity Table 1 calorie-goal adherence; SMD x SMART SD of J (transfer)")),
                single_trial=dict(SMART=smart[0] / a[0], SMARTER=smarter[0] / a[1]),
                fitted=dict(SMART=kc * a[0], SMARTER=kc * a[1]),
                J_E_G_path={str(m): kc * fe.shape_s(m, shape["r_inf"], shape["tau_m"]) for m in (0, 3, 6, 9, 12)},
                mean_0_12=kc * a[1], note="Guidance increment over Analytics only; the whole-intervention level (CALERIE, SMART PDA+FB arm) is not used")


def main(B=2000):
    obs = e5r.observed()
    tb = theobald_subgroups()
    full = revision_fit(obs)
    unident = [k for k in ("theta_up", "theta_down") if not full["profiles"][k]["identified"]]
    ratio = 1.0 if tb["symmetric"] else tb["ratio_fail_succ"]
    ref = constrained_fit(obs, ratio) if unident else dict(psi_A=full["best"]["psi_A"], theta_up=full["best"]["theta_up"], theta_down=full["best"]["theta_down"])
    cal = calerie(B)
    kap = kappa_fit(cal["reference"])
    kap_sens = {k: kappa_fit(v) for k, v in cal["sensitivity"].items()}
    r5r = json.load(open(fe.R5R_EST))
    out = dict(schema="fg_reset_001.s1", prereg="docs/fg_reset_001_s1_prereg.md",
               revision=dict(theobald=tb, unconstrained=full, not_identified=unident, rule_applied=tb["constraint"] if unident else "unconstrained",
                             reference=ref, R5r=dict(psi_A=r5r["psi_A"]["psi_A"], ci=r5r["psi_A"]["ci"], fitted=r5r["psi_A"]["fitted"])),
               J_sessions=dict(value=r5r["J_sessions"]["J_sessions"], ci=r5r["J_sessions"]["ci"], status="kept (R5r indirect)"),
               content=dict(reference="J_content = J_sessions (R5r)", phys_can=PHYS_CAN),
               energy=dict(calerie=cal, kappa=kap, kappa_sensitivity=kap_sens,
                           reference=dict(kappa=kap["kappa"], r_inf=cal["reference"]["r_inf"], tau_m=cal["reference"]["tau_m"]),
                           R5r=dict(J_E=r5r["nutrition"]["J_E"]["value"], form="constant")))
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
    rv = r["revision"]
    print(json.dumps(dict(theobald={k: v for k, v in rv["theobald"].items() if k != "note"}, best=rv["unconstrained"]["best"],
                          profiles={k: (v["set"], v["identified"]) for k, v in rv["unconstrained"]["profiles"].items()},
                          sv=rv["unconstrained"]["weighted_singular_values"], rule=rv["rule_applied"], reference=rv["reference"] if "profiles" not in rv["reference"] else
                          {k: v for k, v in rv["reference"].items() if k != "profiles"} | {"sets": {k: v["set"] for k, v in rv["reference"]["profiles"].items()}}),
                     indent=1, default=str))
    e = r["energy"]
    print(json.dumps(dict(rho=e["calerie"]["rho"], ref=e["calerie"]["reference"], prof=e["calerie"]["profile"],
                          boot={k: v for k, v in e["calerie"]["bootstrap"].items() if k != "shape_band"},
                          sens={k: {kk: v[kk] for kk in ("J0", "J_inf", "tau_m", "chi2")} for k, v in e["calerie"]["sensitivity"].items()},
                          quad=e["calerie"]["check_integral_mean_vs_quadrature"],
                          kappa={k: v for k, v in e["kappa"].items() if k != "observations"},
                          kappa_sens={k: (v["kappa"], v["ci"]) for k, v in e["kappa_sensitivity"].items()}), indent=1, default=str))
    print("seconds", time.time() - t0)
