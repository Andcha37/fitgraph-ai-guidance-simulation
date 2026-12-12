"""FG-RESET-001-R6-C C4-RCT-A2: growth-function shape comparison (docs/fg_reset_001_r6c_c4_rct_a2_prereg.md, 9c7129b).

  L  f(T) = beta ln(1 + T/c_S)     E  f(T) = A (1 - exp(-k T))     H  f(T) = A T/(K + T)
Stimulus G1 (g = w_L F f_s(V/F)), structure M0, Lyristakis 2026 (CC BY 4.0) only; Pelland rows are never read
(r for ROMC = the R2 strength constant 0.9422, read from calibration/fg_r2_estimates.json).
  py -3.13 src/fg_r6c_c4_rct_a2.py   -> calibration/fg_r6c_c4_rct_a2.json
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r6c_c4_rct as R  # noqa: E402
import fg_r6c_c4_rct_a1 as A  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

OUT = os.path.join(R.ROOT, "calibration", "fg_r6c_c4_rct_a2.json")
R_IMP = json.load(open(os.path.join(R.ROOT, "calibration", "fg_r2_estimates.json")))["strength"]["r_imputed"]
FORMS = ("L", "E", "H")
PNAMES = dict(L=("ln_beta", "ln_c_S"), E=("ln_A", "ln_k"), H=("ln_A", "ln_K"))
G_REF = 2.0 * float(fp.f_s(3.0))          # V = 6 over F = 2, moderate load: g = 1.5 per week


def f_of(form, T, p1, p2):
    T = np.asarray(T, float)
    a, b = math.exp(p1), math.exp(p2)
    if form == "L":
        return a * np.log1p(T / b)
    if form == "E":
        return a * (-np.expm1(-b * T))
    return a * T / (b + T)


def fprime0(form, p1, p2):
    a, b = math.exp(p1), math.exp(p2)
    return a / b if form in ("L", "H") else a * b


def _prep(d):
    d = d.copy()
    F = d["freq"].astype(float)
    F = F.where(F.notna(), 1.0)
    F = np.where((d["V"] > 0) & (F < 1.0), 1.0, F)
    d["F"] = np.where(d["V"] > 0, F, 1.0)
    d["g"] = A.g_of("G1", d["V"], d["F"], d["wL"])
    d["dose"] = d["g"] * d["weeks"]
    d["agez"] = (d["age"] - 40.0) / 10.0
    d["isD2"] = 1.0
    d["sidx"] = pd.factorize(d["study"])[0]
    return d.reset_index(drop=True)


def data_fit():
    d, exc = R.data_d2(R_IMP)
    return _prep(d), exc


def data_ind():
    """The 8 Lyristakis studies excluded from the fit (same inclusion and dose rules)."""
    _, exc = R.data_d2(R_IMP)
    keep = set(exc["pelland_duplicates"]) | set(exc["jyvaskyla_group"])
    dup, jyv = R.PELLAND_DUP, R.EXCL_JYV
    R.PELLAND_DUP, R.EXCL_JYV = set(), re.compile(r"(?!x)x")
    try:
        d, _ = R.data_d2(R_IMP)
    finally:
        R.PELLAND_DUP, R.EXCL_JYV = dup, jyv
    d = d[d["study"].isin({f"L{n}" for n in keep})]
    d = _prep(d)
    d["set"] = np.where(d["study"].isin({f"L{n}" for n in exc["pelland_duplicates"]}), "a_pelland_dup", "b_jyvaskyla")
    return d


class FModel(R.Model):
    """y = delta + f(dose) + u_s + e; theta = [delta_D1 (fixed 0, unused), delta, p1, p2, ln_tau2, ln_omega2]."""

    def __init__(self, d, form):
        super().__init__(d, R.MODELS["M0"])
        self.form = form
        self.names = ["delta_D1", "delta"] + list(PNAMES[form]) + ["ln_tau2", "ln_omega2"]

    def mean(self, th, dose=None, Xb=None, Xc=None, D2=None):
        dose = self.dose if dose is None else dose
        return th[1] + f_of(self.form, dose, th[2], th[3])

    def unpack(self, th):
        return th[0:2], None, None, math.exp(th[-2]), math.exp(th[-1])

    def start(self):
        th = np.zeros(6)
        th[2], th[3] = {"L": (math.log(0.05), math.log(0.3)), "E": (math.log(0.2), math.log(0.1)), "H": (math.log(0.2), math.log(5.0))}[self.form]
        th[4], th[5] = math.log(0.002), math.log(0.002)
        return th

    def fit(self, th0=None, mask=None, fixed=None):
        fx = {0: 0.0}
        if fixed:
            fx.update(fixed)
        th0 = self.start() if th0 is None else np.array(th0, float)
        best = None
        starts = [th0] if fixed else [th0] + [np.r_[th0[:3], th0[3] + s, th0[4:]] for s in (-2.0, 2.0)] + [np.r_[th0[:2], th0[2] + 1.0, th0[3:]]]
        for s0 in starts:
            t, f = R.Model.fit(self, s0, mask=mask, fixed=fx)
            if best is None or f < best[1]:
                best = (t, f)
        return best


def curves(form, th):
    out = {}
    for lab, g in (("V6F2", G_REF), ("V3F1", float(fp.f_s(3.0))), ("V10F3", 3.0 * float(fp.f_s(10 / 3)))):
        out[lab] = {w: float(f_of(form, g * w, th[2], th[3])) for w in (4, 12, 26, 52)}
    return out


def checks(m, th):
    form, p1, p2, dl = m.form, th[2], th[3], th[1]
    out = {}
    cells, ok = [], True
    for sx, rows in R.AHT.items():
        for age, mu, sd, n in rows:
            p = {V: 100 * (math.exp(dl + float(f_of(form, float(A.g_of("G1", V, 2.0, 1.0)) * 22, p1, p2))) - 1) for V in (4, 6, 12)}
            lo, hi = mu - 1.96 * sd / math.sqrt(n), mu + 1.96 * sd / math.sqrt(n)
            ok &= lo <= p[6] <= hi
            cells.append(dict(sex=sx, age=age, printed=mu, ci=[lo, hi], pred_V4=p[4], pred_V6=p[6], pred_V12=p[12], inside=lo <= p[6] <= hi))
    rat = {sx: R.AHT[sx][2][1] / R.AHT[sx][0][1] for sx in ("M", "F")}
    ratio_ok = all(abs(1.0 - r) <= 0.15 for r in rat.values())          # M0: no age term, model ratio = 1
    out["C2_ahtiainen"] = dict(cells=cells, printed_age_ratio=rat, model_age_ratio=1.0, passes=bool(ok and ratio_ok),
                               cells_inside=sum(c["inside"] for c in cells), known_comparison=True)
    s1 = math.exp(float(f_of(form, fp.W_LOAD_HIGH * float(fp.f_s(1.0)) * 52, p1, p2))) - 1
    out["C3_SV1"] = dict(gain=s1, passes=0.25 <= s1 <= 0.60)
    out["C3b_SV1_population"] = dict(gain=s1, passes=0.25 <= s1 <= 0.60, note="M0 has no sex/age term: same as C3")
    one = float(f_of(form, float(fp.f_s(1.0)) * 10, p1, p2))
    three = float(f_of(form, float(fp.f_s(3.0)) * 10, p1, p2))
    r23 = {F: float(f_of(form, float(A.g_of("G1", F, F, 1.0)) * 10, p1, p2)) / float(f_of(form, float(A.g_of("G1", 3 * F, F, 1.0)) * 10, p1, p2)) for F in (2, 3)}
    out["C4_SV2"] = dict(ratio=one / three, ratio_per_session_F2=r23[2], ratio_per_session_F3=r23[3], window=[0.6, 0.85], passes=0.6 <= one / three <= 0.85)
    out["C6_roberts"] = dict(passes=None, note="M0 has no sex term: not testable")
    g12, g52 = (float(f_of(form, G_REF * w, p1, p2)) for w in (12, 52))
    out["C7_borde"] = dict(f12=g12, f52=g52, passes=g12 > 0 and g52 > g12)
    out["C8_monotone"] = dict(fprime0=fprime0(form, p1, p2), passes=True, note="f' > 0 by construction")
    return out


def pairs(d, pred):
    """Within-study same-scale contrasts on y: training - control, frequency at equal V, sets at equal F."""
    res = dict(train_vs_control=[], freq_equal_V=[], sets_equal_F=[])
    d = d.assign(pred=pred)
    for (s, up), g in d.groupby(["study", "upper"]):
        ctrl = g[g["control"] == 1]
        ex = g[g["control"] == 0]
        for _, c in ctrl.iterrows():
            for _, e in ex.iterrows():
                res["train_vs_control"].append((e["y"] - c["y"], e["pred"] - c["pred"]))
        rows = list(ex.itertuples())
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if abs(a.V - b.V) <= 0.1 * max(a.V, b.V) and a.F != b.F:
                    hi, lo = (a, b) if a.F > b.F else (b, a)
                    res["freq_equal_V"].append((hi.y - lo.y, hi.pred - lo.pred))
                if a.F == b.F and abs(a.V - b.V) > 0.1 * max(a.V, b.V):
                    hi, lo = (a, b) if a.V > b.V else (b, a)
                    res["sets_equal_F"].append((hi.y - lo.y, hi.pred - lo.pred))
    out = {}
    for k, v in res.items():
        if not v:
            out[k] = dict(n=0)
            continue
        o, p = np.array(v).T
        out[k] = dict(n=len(v), obs_mean=float(o.mean()), pred_mean=float(p.mean()), bias=float((p - o).mean()), mae=float(np.abs(p - o).mean()))
    return out


def err(o, p):
    e = np.asarray(p) - np.asarray(o)
    return dict(n=int(len(e)), bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e * e).mean())))


def job(form):
    d, exc = data_fit()
    m = FModel(d, form)
    th, nll = m.fit()
    # LOSO
    lp, pred = {}, np.zeros(len(d))
    for s in np.unique(m.s):
        mask = m.s != s
        t, _ = m.fit(th, mask=mask)
        lp[int(s)] = m.pred_logdens(t, m.s == s)
        pred[m.s == s] = m.mean(t)[m.s == s]
    prof = {m.names[i]: R.profile(m, th, nll, i) for i in (1, 2, 3)}
    # long holdout
    long_st = set(d.loc[(d["control"] == 0) & (d["weeks"] > 26), "study"])
    maskL = ~d["study"].isin(long_st).to_numpy()
    tL, _ = m.fit(th, mask=maskL)
    lpl = sum(m.pred_logdens(tL, (d["study"] == s).to_numpy()) for s in long_st)
    nl = int((~maskL).sum())
    sid = dict(zip(d["sidx"], d["study"]))
    lp_in = sum(v for s, v in lp.items() if sid[s] not in long_st)
    n_in = int(maskL.sum())
    trainedL = (~maskL) & (d["control"].to_numpy() == 0)
    long = dict(studies=len(long_st), arms=nl, lpd_per_arm=lpl / nl, lpd_per_arm_within=lp_in / n_in,
                err_all=err(m.y[~maskL], m.mean(tL)[~maskL]), err_trained=err(m.y[trainedL], m.mean(tL)[trainedL]),
                passes=bool(lpl / nl >= lp_in / n_in - 1.0))
    tr = d["control"].to_numpy() == 0
    res = dict(form=form, theta=dict(zip(m.names, map(float, th))), m2ll=2 * nll, k=5, aic=2 * nll + 10,
               loso=dict(lpd=float(sum(lp.values())), err_all=err(m.y, pred), err_trained=err(m.y[tr], pred[tr]),
                         err_control=err(m.y[~tr], pred[~tr])),
               profile=prof, identified=bool(prof[m.names[2]]["bounded"] and prof[m.names[3]]["bounded"]),
               curves=curves(form, th), fprime0=fprime0(form, th[2], th[3]), checks=checks(m, th), C5_long=long,
               contrasts_loso=pairs(d, pred))
    # independent held-out studies
    di = data_ind()
    mi = FModel(di, form)
    pi_ = mi.mean(th)
    trI = di["control"].to_numpy() == 0
    lpi = sum(mi.pred_logdens(th, (di["study"] == s).to_numpy()) for s in di["study"].unique())
    res["independent"] = dict(studies=int(di["study"].nunique()), arms=int(len(di)), lpd_per_arm=float(lpi / len(di)),
                              err_all=err(di["y"], pi_), err_trained=err(di["y"][trI], pi_[trI]),
                              by_set={k: err(di.loc[di["set"] == k, "y"], pi_[(di["set"] == k).to_numpy()]) for k in sorted(di["set"].unique())},
                              contrasts=pairs(di, pi_))
    return form, res, th.tolist()


def boot_job(arg):
    form, th, seeds = arg
    d, _ = data_fit()
    out = []
    studies = d["study"].unique()
    for sd in seeds:
        rng = np.random.default_rng(sd)
        pick = rng.choice(studies, len(studies), replace=True)
        db = pd.concat([d[d["study"] == s].assign(study=f"{s}#{j}") for j, s in enumerate(pick)], ignore_index=True)
        db["sidx"] = pd.factorize(db["study"])[0]
        mb = FModel(db, form)
        tb, _ = mb.fit(np.array(th))
        out.append(tb.tolist())
    return out


def main():
    t0 = time.time()
    d, exc = data_fit()
    out = dict(prereg="docs/fg_reset_001_r6c_c4_rct_a2_prereg.md (9c7129b)", data="Lyristakis 2026 ESM 15 only (CC BY 4.0); Pelland not read",
               r_imputed=R_IMP, arms=int(len(d)), studies=int(d["study"].nunique()), controls=int(d["control"].sum()), excluded=exc, forms={})
    with mp.Pool(3) as pool:
        res = pool.map(job, FORMS)
    TH = {}
    for form, r, th in res:
        out["forms"][form], TH[form] = r, th
    print("fits", round(time.time() - t0), flush=True)
    seeds = [R.SEED + i for i in range(500)]
    with mp.Pool(6) as pool:
        parts = pool.map(boot_job, [(form, TH[form], seeds[i::2]) for form in FORMS for i in range(2)])
    for fi, form in enumerate(FORMS):
        B = np.array(parts[2 * fi] + parts[2 * fi + 1])
        nm = out["forms"][form]["theta"].keys()
        cur = {f"{lab}|{w}": [float(f_of(form, gg * w, b[2], b[3])) for b in B]
               for lab, gg in (("V6F2", G_REF), ("V3F1", float(fp.f_s(3.0))), ("V10F3", 3.0 * float(fp.f_s(10 / 3)))) for w in (4, 12, 26, 52)}
        fp0 = [fprime0(form, b[2], b[3]) for b in B]
        out["forms"][form]["bootstrap"] = dict(
            B=len(B), ci={n: [float(np.quantile(B[:, i], 0.025)), float(np.quantile(B[:, i], 0.975))] for i, n in enumerate(nm) if i > 0},
            corr_p1_p2=float(np.corrcoef(B[:, 2], B[:, 3])[0, 1]),
            curves_ci={k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in cur.items()},
            fprime0_ci=[float(np.quantile(fp0, 0.025)), float(np.quantile(fp0, 0.975))])
    gates = {f: dict(C1=r["identified"], C2=r["checks"]["C2_ahtiainen"]["passes"], C4=r["checks"]["C4_SV2"]["passes"], C5=r["C5_long"]["passes"])
             for f, r in out["forms"].items()}
    out["gates"] = gates
    passing = [f for f, g in gates.items() if all(g.values())]
    if passing:
        best = max(passing, key=lambda f: out["forms"][f]["loso"]["lpd"])
        close = [f for f in passing if out["forms"][best]["loso"]["lpd"] - out["forms"][f]["loso"]["lpd"] <= 2.0]
        rec = min(close, key=lambda f: abs(out["forms"][f]["loso"]["err_trained"]["bias"]))
    else:
        rec = None
    out["recommended"] = rec
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("done", gates, rec, out["seconds"])


if __name__ == "__main__":
    main()
