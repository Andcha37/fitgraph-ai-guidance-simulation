"""FG-RESET-001-R6-C C4-RCT: OPL-free joint estimation of the strength adaptation amplitude beta and dose constant c_S
(docs/fg_reset_001_r6c_c4_rct_prereg.md, 8b9ef50).

  y_i = delta_D + beta(z_i) ln(1 + g_i W_i / c_S(z_i)) + u_s + e_i,   u_s ~ N(0, omega2), e_i ~ N(0, v_i + tau2)

D1 = Pelland 2026 1RM arms (R2 selection; OPL beta NOT used), D2 = Lyristakis 2026 controlled RCTs (Springer ESM 15).
  py -3.13 src/fg_r6c_c4_rct.py            all steps -> calibration/fg_r6c_c4_rct.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_estimate as r2  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

ROOT = r2.ROOT
LYR = os.path.join(r2.DATA2, "lyristakis2026_figshare", "ESM15.xlsx")
OUT = os.path.join(ROOT, "calibration", "fg_r6c_c4_rct.json")
SEED = 20261210
CHI1 = r2.CHI1
LOWER_CODES, UPPER_CODES = {1: "squat", 2: "leg press", 4: "deadlift", 3: "knee ext", 6: "unilat knee ext"}, \
    {7: "bench", 8: "chest press", 9: "pectoral", 10: "arm cross"}
SINGLE = {3, 6, 9, 10}
EXCL_JYV = re.compile(r"H[aä]kkinen K|Ahtiainen|Holviala")
PELLAND_DUP = {("carroll", 1998), ("mcbride", 2003), ("schlumberger", 2001), ("arazi", 2021)}


# ------------------------------------------------------------------ data
def _romc(pre, sdpre, post, sdpost, n, r):
    return sdpre ** 2 / (n * pre ** 2) + sdpost ** 2 / (n * post ** 2) - 2 * r * sdpre * sdpost / (n * pre * post)


def data_d1() -> pd.DataFrame:
    d = r2.pelland("Strength")
    d = d[d["str.one.rm"] == "yes"].copy()
    r_med = d.attrs["r_imputed"]
    sexm = d["sex.male"].astype(float) / 100.0
    load = d["load.fractional"] / 100.0
    out = pd.DataFrame(dict(
        D="D1", study="P" + d["number"].astype(str), y=d["y"].values, v=d["v"].values, weeks=d["weeks"].values,
        V=d["sets.week.fractional"].values, V_direct=d["sets.week.direct"].values,
        wL=[1.0 if not np.isfinite(x) else fp.w_load(x) for x in load], pct1rm=d["load.fractional"].values,
        female=(1 - sexm.fillna(sexm.median())).values, upper=(d["upper.lower"] == "upper").astype(float).values,
        age=d["age"].values, trained=(d["train.status"] == "trained").astype(float).values,
        single=(d["test.multi.joint.vs.single.joint"] == "single-joint").astype(float).values,
        freq=d["frequency.fractional"].values, failure=d["percentage.failure.fractional"].values / 100.0,
        bw=d["body.mass"].values, nrm=0.0, control=(d["sets.week.fractional"] == 0).astype(float).values,
        author=d["first.author"].astype(str).values, year=d["year"].values))
    out.attrs["r_imputed"] = r_med
    return out


def data_d2(r_imp: float, k_ex: str = "1", nrm: bool = False) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(LYR, sheet_name="Combined", header=None)
    a = raw.iloc[2:].reset_index(drop=True)
    a.columns = range(raw.shape[1])
    a = a.apply(pd.to_numeric, errors="coerce")
    refs = pd.read_excel(LYR, sheet_name="References", header=None).iloc[1:, 1:3]
    refs.columns = ["num", "ref"]
    refs["num"] = pd.to_numeric(refs["num"], errors="coerce")

    def key(s):
        s = str(s)
        m = re.search(r"\b(19|20)\d\d\b", s)
        return re.split(r"[ ,]", s.strip())[0].lower(), int(m.group()) if m else None
    refs["key"] = refs["ref"].map(key)
    drop_dup = set(refs.loc[refs["key"].isin(PELLAND_DUP), "num"])
    drop_jyv = set(refs.loc[refs["ref"].astype(str).str.contains(EXCL_JYV), "num"])
    excluded = dict(pelland_duplicates=sorted(int(x) for x in drop_dup), jyvaskyla_group=sorted(int(x) for x in drop_jyv),
                    refs={int(n): str(r)[:80] for n, r in zip(refs["num"], refs["ref"]) if n in drop_dup | drop_jyv})
    a = a[~a[0].isin(drop_dup | drop_jyv)]
    rows, skipped = [], dict(test=0, movement=0, missing=0, dose=0)
    ok_tests = {1} if not nrm else {1, 2, 3, 4, 5, 6, 7}
    for _, r in a.iterrows():
        ctrl = r[1] == 1
        for base, codes, up in ((7, LOWER_CODES, 0.0), (13, UPPER_CODES, 1.0)):
            test, mov, pre, sdpre, post, sdpost = (r[base + i] for i in range(6))
            if not np.isfinite(pre):
                continue
            if test not in ok_tests:
                skipped["test"] += 1
                continue
            if mov not in codes:
                skipped["movement"] += 1
                continue
            if not (np.isfinite(post) and pre > 0 and post > 0 and np.isfinite(r[3]) and np.isfinite(r[25] if not ctrl else 1.0)
                    and np.isfinite(r[4])):
                skipped["missing"] += 1
                continue
            n = float(r[3])
            sdpre = sdpre if np.isfinite(sdpre) else np.nan
            sdpost = sdpost if np.isfinite(sdpost) else np.nan
            if ctrl:
                V, wL, weeks = 0.0, 1.0, np.nan
            else:
                sets, freq, nex = r[19], r[24], r[21]
                if not (np.isfinite(sets) and np.isfinite(freq) and np.isfinite(r[25])):
                    skipped["dose"] += 1
                    continue
                kk = 1.0 if k_ex == "1" else 2.0 if k_ex == "2" else max(1.0, (nex if np.isfinite(nex) else 6.0) / 6.0)
                V = sets * freq * kk
                wL = 1.0 if not np.isfinite(r[22]) else fp.w_load(r[22] / 100.0)
                weeks = r[25]
            rows.append(dict(D="D2", study=f"L{int(r[0])}", n=n, pre=pre, sdpre=sdpre, post=post, sdpost=sdpost, weeks=weeks, V=V,
                             V_direct=V, wL=wL, pct1rm=r[22] if not ctrl else np.nan,
                             female={1: 0.0, 2: 1.0, 3: 0.5}.get(int(r[6]) if np.isfinite(r[6]) else 3, 0.5), upper=up, age=r[4],
                             trained=float(r[2] == 2), single=float(mov in SINGLE), freq=r[24] if not ctrl else 0.0,
                             failure=np.nan, bw=np.nan, nrm=float(test != 1), control=float(ctrl), author=str(int(r[0])), year=np.nan))
    d = pd.DataFrame(rows)
    # controls: weeks = the study's exercise-arm duration (controls are measured over the same period)
    wk = d[d["control"] == 0].groupby("study")["weeks"].max()
    d["weeks"] = d["weeks"].fillna(d["study"].map(wk))
    d = d[d["weeks"].notna()].copy()
    cv = (d["sdpre"] / d["pre"])
    cv_med = float(np.nanmedian(cv))
    d["sdpre"] = d["sdpre"].fillna(cv_med * d["pre"])
    d["sdpost"] = d["sdpost"].fillna(d["sdpre"] / d["pre"] * d["post"])
    d["y"] = np.log(d["post"] / d["pre"])
    d["v"] = _romc(d["pre"], d["sdpre"], d["post"], d["sdpost"], d["n"], r_imp)
    d = d[d["v"] > 0]
    excluded["skipped_outcomes"] = skipped
    excluded["cv_imputed"] = cv_med
    return d.reset_index(drop=True), excluded


def combined(k_ex="1", nrm=False, single=True):
    d1 = data_d1()
    d2, exc = data_d2(d1.attrs["r_imputed"], k_ex, nrm)
    d = pd.concat([d1, d2], ignore_index=True, sort=False)
    if not single:
        d = d[d["single"] == 0]
    d["g"] = d["wL"] * fp.f_s(d["V"].values)
    d["dose"] = d["g"] * d["weeks"]
    d["agez"] = (d["age"].fillna(d.groupby("D")["age"].transform("median")) - 40.0) / 10.0
    d["isD2"] = (d["D"] == "D2").astype(float)
    d["sidx"] = pd.factorize(d["study"])[0]
    return d.reset_index(drop=True), exc


# ------------------------------------------------------------------ model
MODELS = {
    "M0": dict(beta=[], c=[]),
    "M1": dict(beta=["female", "upper"], c=[]),
    "M2": dict(beta=["female", "upper", "fem_up"], c=[]),
    "M3": dict(beta=["female", "upper", "fem_up", "agez"], c=[]),
    "M4": dict(beta=["female", "upper", "fem_up", "agez", "trained"], c=[]),
    "M5": dict(beta=["female", "upper", "fem_up", "agez"], c=["upper"]),
}


def design(d, spec):
    d = d.copy()
    d["fem_up"] = d["female"] * d["upper"]
    Xb = d[spec["beta"]].to_numpy(float) if spec["beta"] else np.zeros((len(d), 0))
    Xc = d[spec["c"]].to_numpy(float) if spec["c"] else np.zeros((len(d), 0))
    return Xb, Xc


def names(spec):
    return ["delta_D1", "delta_D2", "ln_b0"] + [f"b_{k}" for k in spec["beta"]] + ["ln_c0"] + [f"c_{k}" for k in spec["c"]] + ["ln_tau2", "ln_omega2"]


class Model:
    def __init__(self, d, spec):
        self.d, self.spec = d, spec
        self.Xb, self.Xc = design(d, spec)
        self.y, self.v = d["y"].to_numpy(float), d["v"].to_numpy(float)
        self.dose, self.D2 = d["dose"].to_numpy(float), d["isD2"].to_numpy(float)
        self.s = d["sidx"].to_numpy(int)
        self.S = int(self.s.max()) + 1
        self.kb, self.kc = self.Xb.shape[1], self.Xc.shape[1]
        self.names = names(spec)

    def unpack(self, th):
        i = 0
        dl = th[0:2]
        i = 2
        lb = th[i] + (self.Xb @ th[i + 1:i + 1 + self.kb] if self.kb else 0.0)
        i += 1 + self.kb
        lc = th[i] + (self.Xc @ th[i + 1:i + 1 + self.kc] if self.kc else 0.0)
        i += 1 + self.kc
        return dl, lb, lc, math.exp(th[i]), math.exp(th[i + 1])

    def mean(self, th, dose=None, Xb=None, Xc=None, D2=None):
        dl, lb, lc, _, _ = self.unpack(th)
        dose = self.dose if dose is None else dose
        D2 = self.D2 if D2 is None else D2
        return dl[0] * (1 - D2) + dl[1] * D2 + np.exp(lb) * np.log1p(dose / np.exp(lc))

    def nll(self, th, mask=None):
        if not np.all(np.isfinite(th)) or abs(th[-1]) > 30 or abs(th[-2]) > 30:
            return 1e12
        _, _, _, t2, w2 = self.unpack(th)
        r = self.y - self.mean(th)
        dd = self.v + t2
        s = self.s
        if mask is not None:
            r, dd, s = r[mask], dd[mask], s[mask]
        A = np.bincount(s, 1 / dd, self.S)
        B = np.bincount(s, r / dd, self.S)
        used = np.bincount(s, minlength=self.S) > 0
        val = np.sum(np.log(dd)) + np.sum(r * r / dd) + np.sum(np.log1p(w2 * A[used])) - np.sum((w2 * B[used] ** 2 / (1 + w2 * A[used])))
        return 0.5 * float(val) if np.isfinite(val) else 1e12

    def start(self):
        th = np.zeros(len(self.names))
        th[2] = math.log(0.1)
        th[3 + self.kb] = math.log(1.0)
        th[-2], th[-1] = math.log(0.002), math.log(0.002)
        return th

    def fit(self, th0=None, mask=None, fixed=None):
        th0 = self.start() if th0 is None else np.array(th0, float)
        free = np.ones(len(th0), bool)
        if fixed:
            for k, val in fixed.items():
                th0[k] = val
                free[k] = False

        def f(z):
            t = th0.copy()
            t[free] = z
            return self.nll(t, mask)
        best = None
        starts = [th0[free]]
        if fixed is None:
            for lc in (-2.0, 0.0, 2.0):
                s0 = th0.copy()
                s0[3 + self.kb] = lc
                starts.append(s0[free])
        for z0 in starts:
            res = minimize(f, z0, method="L-BFGS-B")
            res = minimize(f, res.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=40000, xatol=1e-8, fatol=1e-10))
            if best is None or res.fun < best.fun:
                best = res
        t = th0.copy()
        t[free] = best.x
        return t, float(best.fun)

    def pred_logdens(self, th, mask):
        """Log predictive density of the arms in mask (one study), u_s integrated."""
        _, _, _, t2, w2 = self.unpack(th)
        r = (self.y - self.mean(th))[mask]
        C = np.diag(self.v[mask] + t2) + w2
        sign, ld = np.linalg.slogdet(C)
        return float(-0.5 * (len(r) * math.log(2 * math.pi) + ld + r @ np.linalg.solve(C, r)))


def profile(m, th, nll0, idx, step=0.25, lo_lim=-6.0, hi_lim=6.0):
    """95 % profile interval of parameter idx (others re-maximised), stepping out from the MLE."""
    target = nll0 + CHI1 / 2
    out = {}
    for sgn, key in ((-1, "lo"), (1, "hi")):
        val, prev, t_prev, bounded = th[idx], th[idx], th.copy(), False
        while abs(val - th[idx]) < (hi_lim - lo_lim):
            val = val + sgn * step
            t_new, f = m.fit(t_prev, fixed={idx: val})
            if f > target:
                a, b = prev, val
                for _ in range(12):
                    mid = 0.5 * (a + b)
                    tm, fm = m.fit(t_new, fixed={idx: mid})
                    a, b = (mid, b) if fm <= target else (a, mid)
                out[key] = 0.5 * (a + b)
                bounded = True
                break
            prev, t_prev = val, t_new
            if (sgn < 0 and val < lo_lim) or (sgn > 0 and val > hi_lim):
                break
        if not bounded:
            out[key] = None
    out["bounded"] = out["lo"] is not None and out["hi"] is not None
    return out


def loso(m, th):
    studies = np.unique(m.s)
    lp = {}
    for s in studies:
        mask = m.s != s
        t, _ = m.fit(th, mask=mask)
        lp[int(s)] = m.pred_logdens(t, m.s == s)
    return lp


# ------------------------------------------------------------------ derived quantities
def beta_c(m, th, female, upper, agez, trained=0.0):
    i = 2
    lb = th[i]
    for k, nm in enumerate(m.spec["beta"]):
        x = dict(female=female, upper=upper, fem_up=female * upper, agez=agez, trained=trained)[nm]
        lb += th[i + 1 + k] * x
    i += 1 + m.kb
    lc = th[i]
    for k, nm in enumerate(m.spec["c"]):
        lc += th[i + 1 + k] * dict(upper=upper)[nm]
    return math.exp(lb), math.exp(lc)


def gain(m, th, female, upper, age, V, wL, weeks, delta=0.0, trained=0.0):
    b, c = beta_c(m, th, female, upper, (age - 40) / 10, trained)
    g = wL * float(fp.f_s(V))
    return math.exp(delta + b * math.log1p(g * weeks / c)) - 1


AHT = dict(M=[(31.2, 19.0, 8.6, 61), (53.8, 19.4, 9.0, 55), (66.1, 19.7, 10.8, 67)],
           F=[(38.7, 26.7, 13.9, 27), (53.0, 20.0, 12.7, 41), (65.2, 27.0, 14.1, 36)])


def validate(m, th) -> dict:
    out = {}
    dl2 = th[1]
    cells, ok = [], True
    for sx, rows in AHT.items():
        f = 1.0 if sx == "F" else 0.0
        for age, mu, sd, n in rows:
            p = {V: 100 * gain(m, th, f, 0.0, age, V, 1.0, 22.0, delta=dl2) for V in (4, 6, 12)}
            lo, hi = mu - 1.96 * sd / math.sqrt(n), mu + 1.96 * sd / math.sqrt(n)
            ok &= lo <= p[6] <= hi
            cells.append(dict(sex=sx, age=age, printed=mu, ci=[lo, hi], pred_V4=p[4], pred_V6=p[6], pred_V12=p[12], inside=lo <= p[6] <= hi))
    ratio_ok = True
    for sx in ("M", "F"):
        f = 1.0 if sx == "F" else 0.0
        pr = AHT[sx][2][1] / AHT[sx][0][1]
        mr = gain(m, th, f, 0.0, AHT[sx][2][0], 6, 1.0, 22.0, dl2) / gain(m, th, f, 0.0, AHT[sx][0][0], 6, 1.0, 22.0, dl2)
        ratio_ok &= abs(mr - pr) <= 0.15
        cells.append(dict(sex=sx, ratio_old_young_printed=pr, ratio_model=mr))
    out["C2_ahtiainen"] = dict(cells=cells, passes=bool(ok and ratio_ok), cells_inside=sum(1 for c in cells if c.get("inside")),
                               note="22 weeks, 2 x 3 sets/week (V = 6 main), w_L = 1, lower lift (leg press), untrained, raw change incl. D2 background delta")
    # S-V1 (existing, age/sex-free definition: median arm of the fit) and S-V1 for its own population
    g1 = fp.W_LOAD_HIGH * float(fp.f_s(1.0))

    def sv1(f, up, age):
        b, c = beta_c(m, th, f, up, (age - 40) / 10)
        return math.exp(b * math.log1p(g1 * 52 / c)) - 1
    med_age = float(np.median(m.d["age"].dropna()))
    medf = float(np.median(m.d["female"]))
    s_all = {f"{'F' if f else 'M'}_{'upper' if up else 'lower'}": sv1(f, up, med_age) for f in (0.0, 1.0) for up in (0.0, 1.0)}
    s_pop = 0.6 * (0.5 * sv1(1.0, 0.0, 48) + 0.5 * sv1(1.0, 1.0, 48)) + 0.4 * (0.5 * sv1(0.0, 0.0, 48) + 0.5 * sv1(0.0, 1.0, 48))
    s_med = sv1(medf, 0.5, med_age) if not m.spec["c"] else 0.5 * (sv1(medf, 0.0, med_age) + sv1(medf, 1.0, med_age))
    out["C3_SV1_existing"] = dict(gain_fit_median_arm=s_med, by_sex_lift=s_all, window=[0.25, 0.60], passes=0.25 <= s_med <= 0.60,
                                  note="R2 definition: V = 1, high load class, 52 weeks, at the fitted data's median arm")
    out["C3b_SV1_population"] = dict(gain=s_pop, passes=0.25 <= s_pop <= 0.60, note="age 48, 60 % women, upper/lower averaged")
    ratios = {}
    for f in (0.0, 1.0):
        for up in (0.0, 1.0):
            b, c = beta_c(m, th, f, up, 0.0)
            one = b * math.log1p(float(fp.f_s(1.0)) * 10 / c)
            three = b * math.log1p(float(fp.f_s(3.0)) * 10 / c)
            ratios[f"{'F' if f else 'M'}_{'upper' if up else 'lower'}"] = one / three
    out["C4_SV2"] = dict(ratios=ratios, window=[0.6, 0.85], passes=all(0.6 <= r <= 0.85 for r in ratios.values()))
    # C6 Roberts sign, C7 Borde sign
    gm_u, gf_u = gain(m, th, 0, 1, 25, 6, 1, 10), gain(m, th, 1, 1, 25, 6, 1, 10)
    gm_l, gf_l = gain(m, th, 0, 0, 25, 6, 1, 10), gain(m, th, 1, 0, 25, 6, 1, 10)
    out["C6_roberts"] = dict(upper_F_minus_M=gf_u - gm_u, lower_F_minus_M=gf_l - gm_l, passes=gf_u > gm_u)
    g12, g52 = gain(m, th, 0.5, 0, 70, 6, 1, 12), gain(m, th, 0.5, 0, 70, 6, 1, 52)
    out["C7_borde"] = dict(age70_12wk=g12, age70_52wk=g52, passes=g12 > 0 and g52 > g12)
    return out


def grid52(m, th):
    """52-week trained gains (no ageing, no background) at engine-typical weekly V and moderate load, by sex x age x lift."""
    res = {}
    for f in (0.0, 1.0):
        for up in (0.0, 1.0):
            for age in (20, 30, 45, 60):
                for V in (3, 6, 10):
                    res[f"{'F' if f else 'M'}|{'upper' if up else 'lower'}|{age}|V{V}"] = gain(m, th, f, up, age, V, 1.0, 52.0)
    return res


def fit_report(m, th, nll):
    k = len(th)
    return dict(theta=dict(zip(m.names, map(float, th))), m2ll=2 * nll, aic=2 * nll + 2 * k, k=k)


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    d, exc = combined()
    out = dict(prereg="docs/fg_reset_001_r6c_c4_rct_prereg.md (8b9ef50)", data_sha256=hashlib.sha256(open(LYR, "rb").read()).hexdigest(),
               excluded=exc, opl_used=False)
    out["data"] = dict(arms=int(len(d)), studies=int(d["study"].nunique()),
                       by_D={D: dict(arms=int((d["D"] == D).sum()), studies=int(d.loc[d["D"] == D, "study"].nunique()),
                                     control_arms=int(((d["D"] == D) & (d["control"] == 1)).sum()),
                                     age=[float(d.loc[d["D"] == D, "age"].min()), float(d.loc[d["D"] == D, "age"].median()), float(d.loc[d["D"] == D, "age"].max())],
                                     weeks=[float(d.loc[d["D"] == D, "weeks"].min()), float(d.loc[d["D"] == D, "weeks"].max())],
                                     dose=[float(d.loc[d["D"] == D, "dose"].min()), float(d.loc[d["D"] == D, "dose"].median()), float(d.loc[d["D"] == D, "dose"].max())])
                             for D in ("D1", "D2")},
                       female_share_mean=float(d["female"].mean()), upper_share=float(d["upper"].mean()), trained_share=float(d["trained"].mean()))
    fits, M = {}, {}
    for name, spec in MODELS.items():
        m = Model(d, spec)
        th, nll = m.fit()
        lp = loso(m, th)
        M[name] = (m, th, nll)
        fits[name] = dict(**fit_report(m, th, nll), loso_lpd=float(sum(lp.values())), loso_per_study=lp)
        print(name, round(2 * nll, 2), round(fits[name]["loso_lpd"], 2), round(time.time() - t0), flush=True)
    best = max(fits, key=lambda k: fits[k]["loso_lpd"])
    # profile intervals of every parameter in every candidate (needed for the selection rule)
    for name, (m, th, nll) in M.items():
        fits[name]["profile"] = {m.names[i]: profile(m, th, nll, i) for i in range(len(th) - 2)}
        print("profile", name, round(time.time() - t0), flush=True)
    order = ["M0", "M1", "M2", "M3", "M4", "M5"]
    sel = None
    for name in order:
        f = fits[name]
        added = [k for k in f["profile"] if k.startswith("b_") or k.startswith("c_")]
        ci_ok = all(f["profile"][k]["bounded"] and (f["profile"][k]["lo"] > 0 or f["profile"][k]["hi"] < 0) for k in added)
        f["within_2_of_best"] = fits[best]["loso_lpd"] - f["loso_lpd"] <= 2.0
        f["added_terms_ci_exclude_0"] = ci_ok
        if sel is None and f["within_2_of_best"] and ci_ok:
            sel = name
    out["fits"] = {k: {kk: vv for kk, vv in v.items() if kk != "loso_per_study"} for k, v in fits.items()}
    out["best_loso"], out["selected"] = best, sel
    if sel is None:
        out["selection_note"] = "no candidate satisfied the rule"
        json.dump(out, open(OUT, "w"), indent=1, default=float)
        return
    m, th, nll = M[sel]
    ic = m.names.index("ln_c0")
    out["c_S_identified"] = fits[sel]["profile"]["ln_c0"]["bounded"]
    # bootstrap
    rng = np.random.default_rng(SEED)
    studies = d["study"].unique()
    boot = []
    for b in range(500):
        pick = rng.choice(studies, len(studies), replace=True)
        db = pd.concat([d[d["study"] == s].assign(study=f"{s}#{j}") for j, s in enumerate(pick)], ignore_index=True)
        db["sidx"] = pd.factorize(db["study"])[0]
        mb = Model(db, m.spec)
        tb, _ = mb.fit(th)
        boot.append(tb)
        if b % 50 == 0:
            print("boot", b, round(time.time() - t0), flush=True)
    boot = np.array(boot)
    out["bootstrap"] = dict(B=len(boot), ci={m.names[i]: [float(np.quantile(boot[:, i], 0.025)), float(np.quantile(boot[:, i], 0.975))] for i in range(len(th))},
                            corr_lnb0_lnc0=float(np.corrcoef(boot[:, 2], boot[:, ic])[0, 1]))
    out["validation"] = validate(m, th)
    g = grid52(m, th)
    gb = np.array([list(grid52(m, tb).values()) for tb in boot[:200]])
    out["grid52"] = {k: dict(est=v, ci=[float(np.quantile(gb[:, j], 0.025)), float(np.quantile(gb[:, j], 0.975))]) for j, (k, v) in enumerate(g.items())}
    # C5 duration extrapolation: studies with any D2 exercise arm > 26 weeks held out
    long_st = set(d.loc[(d["D"] == "D2") & (d["control"] == 0) & (d["weeks"] > 26), "study"])
    mask = ~d["study"].isin(long_st).to_numpy()
    tS, _ = m.fit(th, mask=mask)
    lp_long = [m.pred_logdens(tS, (d["study"] == s).to_numpy()) for s in long_st]
    n_long = int(d["study"].isin(long_st).sum())
    lp_in = sum(v for s, v in fits[sel]["loso_per_study"].items() if d.loc[d["sidx"] == s, "study"].iloc[0] not in long_st)
    n_in = int((~d["study"].isin(long_st)).sum())
    resid = (m.y - m.mean(tS))[~mask]
    out["validation"]["C5_duration"] = dict(long_studies=len(long_st), long_arms=n_long, lpd_per_arm_long=float(sum(lp_long) / max(1, n_long)),
                                            lpd_per_arm_within_loso=float(lp_in / n_in), mean_resid_long=float(resid.mean()),
                                            passes=bool(sum(lp_long) / max(1, n_long) >= lp_in / n_in - 1.0))
    # moderator diagnostics (one at a time on the selected model)
    diag = {}
    for extra in ("freq", "pct1rm_c", "failure_c", "single", "bw_c", "nrm"):
        dd = d.copy()
        dd["pct1rm_c"] = ((dd["pct1rm"] - 75) / 10).fillna(0.0)
        dd["failure_c"] = (dd["failure"] - 0.84).fillna(0.0)
        dd["bw_c"] = ((dd["bw"] - 76) / 10).fillna(0.0)
        dd["freq"] = (dd["freq"] - 2.5).fillna(0.0)
        spec = dict(beta=m.spec["beta"] + [extra], c=m.spec["c"])
        mm = Model(dd, spec)
        t2, n2 = mm.fit(np.r_[th[:3 + m.kb], 0.0, th[3 + m.kb:]])
        pr = profile(mm, t2, n2, mm.names.index(f"b_{extra}"))
        diag[extra] = dict(estimate=float(t2[mm.names.index(f"b_{extra}")]), profile=pr, d_m2ll=float(2 * (nll - n2)))
    out["moderators"] = diag
    # sensitivity: k_ex, nRM tests, single-joint excluded, D1 only, D2 only, direct-only sets in D1
    sens = {}
    for lab, kw in (("k_ex=2", dict(k_ex="2")), ("k_ex=nex/6", dict(k_ex="nex")), ("with_nRM", dict(nrm=True)), ("no_single_joint", dict(single=False))):
        ds, _ = combined(**kw)
        ms = Model(ds, m.spec)
        ts, ns = ms.fit(th)
        sens[lab] = dict(theta=dict(zip(ms.names, map(float, ts))), arms=int(len(ds)), c_profile=profile(ms, ts, ns, ms.names.index("ln_c0")))
    for lab, D in (("D1_only", "D1"), ("D2_only", "D2")):
        ds = d[d["D"] == D].copy()
        ds["sidx"] = pd.factorize(ds["study"])[0]
        ms = Model(ds, m.spec)
        t0_ = th.copy()
        ts, ns = ms.fit(t0_, fixed={0 if D == "D2" else 1: 0.0})
        sens[lab] = dict(theta=dict(zip(ms.names, map(float, ts))), arms=int(len(ds)), c_profile=profile(ms, ts, ns, ms.names.index("ln_c0")))
    dd = d.copy()
    dd.loc[dd["D"] == "D1", "V"] = dd.loc[dd["D"] == "D1", "V_direct"]
    dd["g"] = dd["wL"] * fp.f_s(dd["V"].values)
    dd["dose"] = dd["g"] * dd["weeks"]
    md = Model(dd, m.spec)
    td, nd = md.fit(th)
    sens["D1_direct_sets_only"] = dict(m2ll=2 * nd, m2ll_fractional=2 * nll, theta=dict(zip(md.names, map(float, td))))
    out["sensitivity"] = sens
    adopt = ["C2_ahtiainen", "C4_SV2", "C5_duration"]
    out["adoption"] = dict(C1_c_identified=out["c_S_identified"], **{k: out["validation"][k]["passes"] for k in adopt},
                           C8_monotone="beta > 0 by construction (log link)",
                           adopt=bool(out["c_S_identified"] and all(out["validation"][k]["passes"] for k in adopt)))
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("done", sel, out["adoption"], out["seconds"])


if __name__ == "__main__":
    main()
