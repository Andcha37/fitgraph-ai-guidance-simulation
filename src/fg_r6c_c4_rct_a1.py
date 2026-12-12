"""FG-RESET-001-R6-C C4-RCT amendment A1 (prereg section 8, 3d830ef): strength dose g candidates G0-G3 x beta structures.

  G0  g = w_L f_s(V)            G1  g = w_L F f_s(V/F)
  G2  g = w_L f_s(V/V_h)        G3  g = w_L F f_s(V/(F V_h))
  py -3.13 src/fg_r6c_c4_rct_a1.py   -> calibration/fg_r6c_c4_rct_a1.json
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r6c_c4_rct as R  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

OUT = os.path.join(R.ROOT, "calibration", "fg_r6c_c4_rct_a1.json")
GS = ("G0", "G1", "G2", "G3")
MS = ("M0", "M1", "M3", "M4")


def data(**kw):
    d, exc = R.combined(**kw)
    F = d["freq"].astype(float)
    F = F.where(F.notna(), 1.0)
    F = np.where((d["V"] > 0) & (F < 1.0), 1.0, F)
    d["F"] = np.where(d["V"] > 0, F, 1.0)
    return d, exc


def g_of(G, V, F, wL, Vh=1.0):
    V, F, wL = np.asarray(V, float), np.asarray(F, float), np.asarray(wL, float)
    if G == "G0":
        return wL * fp.f_s(V)
    if G == "G1":
        return wL * F * fp.f_s(V / F)
    if G == "G2":
        return wL * fp.f_s(V / Vh)
    return wL * F * fp.f_s(V / (F * Vh))


class GModel(R.Model):
    def __init__(self, d, spec, G):
        super().__init__(d, spec)
        self.G = G
        self.hasVh = G in ("G2", "G3")
        self.V, self.F, self.wL, self.W = (d[k].to_numpy(float) for k in ("V", "F", "wL", "weeks"))
        if self.hasVh:
            self.names = self.names[:-2] + ["ln_Vh"] + self.names[-2:]
        else:
            self.dose = g_of(G, self.V, self.F, self.wL) * self.W

    def unpack(self, th):
        i = 2
        lb = th[i] + (self.Xb @ th[i + 1:i + 1 + self.kb] if self.kb else 0.0)
        i += 1 + self.kb
        lc = th[i] + (self.Xc @ th[i + 1:i + 1 + self.kc] if self.kc else 0.0)
        return th[0:2], lb, lc, math.exp(th[-2]), math.exp(th[-1])

    def mean(self, th, dose=None, Xb=None, Xc=None, D2=None):
        dl, lb, lc, _, _ = self.unpack(th)
        if dose is None:
            dose = g_of(self.G, self.V, self.F, self.wL, math.exp(th[-3])) * self.W if self.hasVh else self.dose
        D2 = self.D2 if D2 is None else D2
        return dl[0] * (1 - D2) + dl[1] * D2 + np.exp(lb) * np.log1p(dose / np.exp(lc))

    def nll(self, th, mask=None):
        if self.hasVh and abs(th[-3]) > 8:
            return 1e12
        return super().nll(th, mask)

    def start(self):
        return super().start()            # length already includes ln_Vh (0 = V_h 1, the existing value)


def gain(m, th, female, upper, age, V, F, wL, weeks, delta=0.0, trained=0.0):
    b, c = R.beta_c(m, th, female, upper, (age - 40) / 10, trained)
    Vh = math.exp(th[-3]) if m.hasVh else 1.0
    g = float(g_of(m.G, V, F, wL, Vh))
    return math.exp(delta + b * math.log1p(g * weeks / c)) - 1


def validate(m, th):
    out = {}
    dl2 = th[1]
    cells, ok = [], True
    for sx, rows in R.AHT.items():
        f = 1.0 if sx == "F" else 0.0
        for age, mu, sd, n in rows:
            p = {V: 100 * gain(m, th, f, 0.0, age, V, 2.0, 1.0, 22.0, delta=dl2) for V in (4, 6, 12)}
            lo, hi = mu - 1.96 * sd / math.sqrt(n), mu + 1.96 * sd / math.sqrt(n)
            ok &= lo <= p[6] <= hi
            cells.append(dict(sex=sx, age=age, printed=mu, ci=[lo, hi], pred_V4=p[4], pred_V6=p[6], pred_V12=p[12], inside=lo <= p[6] <= hi))
    ratio_ok = True
    for sx in ("M", "F"):
        f = 1.0 if sx == "F" else 0.0
        pr = R.AHT[sx][2][1] / R.AHT[sx][0][1]
        mr = gain(m, th, f, 0, R.AHT[sx][2][0], 6, 2, 1, 22, dl2) / gain(m, th, f, 0, R.AHT[sx][0][0], 6, 2, 1, 22, dl2)
        ratio_ok &= abs(mr - pr) <= 0.15
        cells.append(dict(sex=sx, ratio_old_young_printed=pr, ratio_model=mr))
    out["C2_ahtiainen"] = dict(cells=cells, passes=bool(ok and ratio_ok), cells_inside=sum(1 for c in cells if c.get("inside")))
    med_age, medf = float(np.median(m.d["age"].dropna())), float(np.median(m.d["female"]))
    s1 = {f"{'F' if f else 'M'}_{'upper' if up else 'lower'}": gain(m, th, f, up, med_age, 1, 1, fp.W_LOAD_HIGH, 52) for f in (0.0, 1.0) for up in (0.0, 1.0)}
    smed = 0.5 * (gain(m, th, medf, 0, med_age, 1, 1, fp.W_LOAD_HIGH, 52) + gain(m, th, medf, 1, med_age, 1, 1, fp.W_LOAD_HIGH, 52))
    spop = 0.6 * 0.5 * (gain(m, th, 1, 0, 48, 1, 1, fp.W_LOAD_HIGH, 52) + gain(m, th, 1, 1, 48, 1, 1, fp.W_LOAD_HIGH, 52)) + \
        0.4 * 0.5 * (gain(m, th, 0, 0, 48, 1, 1, fp.W_LOAD_HIGH, 52) + gain(m, th, 0, 1, 48, 1, 1, fp.W_LOAD_HIGH, 52))
    out["C3_SV1_existing"] = dict(gain_fit_median_arm=smed, by_sex_lift=s1, passes=0.25 <= smed <= 0.60)
    out["C3b_SV1_population"] = dict(gain=spop, passes=0.25 <= spop <= 0.60)
    rat = {}
    for F in (1, 2, 3):
        for f in (0.0, 1.0):
            for up in (0.0, 1.0):
                b, c = R.beta_c(m, th, f, up, 0.0)
                Vh = math.exp(th[-3]) if m.hasVh else 1.0
                one = b * math.log1p(float(g_of(m.G, 1 * F, F, 1.0, Vh)) * 10 / c)
                three = b * math.log1p(float(g_of(m.G, 3 * F, F, 1.0, Vh)) * 10 / c)
                rat[f"F{F}|{'F' if f else 'M'}_{'upper' if up else 'lower'}"] = one / three
    out["C4_SV2"] = dict(ratios=rat, window=[0.6, 0.85], passes=all(0.6 <= r <= 0.85 for k, r in rat.items() if k.startswith("F1|")))
    gm_u, gf_u = gain(m, th, 0, 1, 25, 6, 2, 1, 10), gain(m, th, 1, 1, 25, 6, 2, 1, 10)
    gm_l, gf_l = gain(m, th, 0, 0, 25, 6, 2, 1, 10), gain(m, th, 1, 0, 25, 6, 2, 1, 10)
    out["C6_roberts"] = dict(upper_F_minus_M=gf_u - gm_u, lower_F_minus_M=gf_l - gm_l, passes=gf_u > gm_u)
    g12, g52 = gain(m, th, 0.5, 0, 70, 6, 2, 1, 12), gain(m, th, 0.5, 0, 70, 6, 2, 1, 52)
    out["C7_borde"] = dict(age70_12wk=g12, age70_52wk=g52, passes=g12 > 0 and g52 > g12)
    return out


def c5(m, th, d, lp_study):
    long_st = set(d.loc[(d["D"] == "D2") & (d["control"] == 0) & (d["weeks"] > 26), "study"])
    mask = ~d["study"].isin(long_st).to_numpy()
    tS, _ = m.fit(th, mask=mask)
    lp_long = [m.pred_logdens(tS, (d["study"] == s).to_numpy()) for s in long_st]
    n_long = int(d["study"].isin(long_st).sum())
    sid = dict(zip(d["sidx"], d["study"]))
    lp_in = sum(v for s, v in lp_study.items() if sid[s] not in long_st)
    n_in = int((~d["study"].isin(long_st)).sum())
    return dict(long_studies=len(long_st), long_arms=n_long, lpd_per_arm_long=float(sum(lp_long) / n_long), lpd_per_arm_within_loso=float(lp_in / n_in),
                mean_resid_long=float((m.y - m.mean(tS))[~mask].mean()), passes=bool(sum(lp_long) / n_long >= lp_in / n_in - 1.0))


def job(arg):
    G, M = arg
    d, _ = data()
    m = GModel(d, R.MODELS[M], G)
    th, nll = m.fit()
    lp = R.loso(m, th)
    prof = {m.names[i]: R.profile(m, th, nll, i) for i in range(len(th) - 2)}
    return G, M, dict(theta=dict(zip(m.names, map(float, th))), m2ll=2 * nll, aic=2 * nll + 2 * len(th), k=len(th),
                      loso_lpd=float(sum(lp.values())), profile=prof), lp, th.tolist()


def boot_job(arg):
    G, M, th, seeds = arg
    d, _ = data()
    out = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        studies = d["study"].unique()
        pick = rng.choice(studies, len(studies), replace=True)
        db = pd.concat([d[d["study"] == s].assign(study=f"{s}#{j}") for j, s in enumerate(pick)], ignore_index=True)
        db["sidx"] = pd.factorize(db["study"])[0]
        mb = GModel(db, R.MODELS[M], G)
        tb, _ = mb.fit(np.array(th))
        out.append(tb.tolist())
    return out


def main():
    t0 = time.time()
    combos = [(G, M) for G in GS for M in MS]
    with mp.Pool(min(6, os.cpu_count() or 2)) as pool:
        res = pool.map(job, combos)
    fits, LP, TH = {}, {}, {}
    for G, M, f, lp, th in res:
        fits[f"{G}|{M}"], LP[f"{G}|{M}"], TH[f"{G}|{M}"] = f, lp, th
    print("grid", round(time.time() - t0), flush=True)
    best = max(fits, key=lambda k: fits[k]["loso_lpd"])
    order = [f"{G}|{M}" for M in MS for G in GS]          # smallest first: fewer beta terms, then g without V_h
    order.sort(key=lambda k: (fits[k]["k"], k))
    sel = None
    for k in order:
        f = fits[k]
        added = [n for n in f["profile"] if n.startswith("b_") or n.startswith("c_") or n == "ln_Vh"]
        ci_ok = all(f["profile"][n]["bounded"] and (n == "ln_Vh" or f["profile"][n]["lo"] > 0 or f["profile"][n]["hi"] < 0) for n in added)
        f["within_2_of_best"] = fits[best]["loso_lpd"] - f["loso_lpd"] <= 2.0
        f["added_terms_ci_ok"] = ci_ok
        f["c_identified"] = f["profile"]["ln_c0"]["bounded"]
        if sel is None and f["within_2_of_best"] and ci_ok:
            sel = k
    out = dict(prereg="docs/fg_reset_001_r6c_c4_rct_prereg.md section 8 (3d830ef)", opl_used=False, fits=fits, best_loso=best, selected=sel)
    d, exc = data()
    # validation for every combo (cheap) so failures are visible, full extras for the selected one
    out["validation_all"] = {}
    for k in fits:
        G, M = k.split("|")
        m = GModel(d, R.MODELS[M], G)
        th = np.array(TH[k])
        v = validate(m, th)
        v["C5_duration"] = c5(m, th, d, LP[k])
        out["validation_all"][k] = v
        out["fits"][k]["gates"] = dict(C1=fits[k]["c_identified"], C2=v["C2_ahtiainen"]["passes"], C4=v["C4_SV2"]["passes"], C5=v["C5_duration"]["passes"],
                                       C3=v["C3_SV1_existing"]["passes"], C3b=v["C3b_SV1_population"]["passes"])
    print("validation", round(time.time() - t0), flush=True)
    if sel:
        G, M = sel.split("|")
        seeds = [R.SEED + i for i in range(500)]
        chunks = [seeds[i::6] for i in range(6)]
        with mp.Pool(6) as pool:
            parts = pool.map(boot_job, [(G, M, TH[sel], c) for c in chunks])
        boot = np.array([t for p in parts for t in p])
        m = GModel(d, R.MODELS[M], G)
        ic = m.names.index("ln_c0")
        out["bootstrap"] = dict(B=len(boot), ci={m.names[i]: [float(np.quantile(boot[:, i], 0.025)), float(np.quantile(boot[:, i], 0.975))] for i in range(boot.shape[1])},
                                corr_lnb0_lnc0=float(np.corrcoef(boot[:, 2], boot[:, ic])[0, 1]))
        grid = {}
        th = np.array(TH[sel])
        for f in (0.0, 1.0):
            for up in (0.0, 1.0):
                for age in (20, 45, 60):
                    for V, F in ((3, 1), (6, 2), (10, 3)):
                        key = f"{'F' if f else 'M'}|{'upper' if up else 'lower'}|{age}|V{V}F{F}"
                        vals = [gain(m, tb, f, up, age, V, F, 1.0, 52) for tb in boot[:200]]
                        grid[key] = dict(est=gain(m, th, f, up, age, V, F, 1.0, 52), ci=[float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))])
        out["grid52"] = grid
    gates_pass = {k: all(f["gates"][g] for g in ("C1", "C2", "C4", "C5")) for k, f in out["fits"].items()}
    out["gates_pass_any"] = [k for k, v in gates_pass.items() if v]
    out["adoption"] = dict(selected=sel, selected_passes=bool(sel and gates_pass[sel]), adopt=bool(sel and gates_pass[sel]))
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("done", sel, out["adoption"], out["gates_pass_any"], out["seconds"])


if __name__ == "__main__":
    main()
