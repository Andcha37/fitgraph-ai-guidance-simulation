"""FG-RESET-001-R6-C C4 option B: external (Hughes 2001) lambda(a) fixed; OPL estimates the training term given lambda.
Pre-registration: docs/fg_reset_001_r6c_c4_lambda_b_prereg.md. Aggregates only. No engine change.

  ln y_it + Lambda_it = a_i + (b0 + b1 Z_i) ln(1 + t/c) + d0 t + g W_it + e_it,   Lambda_it = int_0^t lambda(age0 + s) ds

  py -3.13 src/fg_r6c_c4_lambda_b.py   -> calibration/fg_r6c_c4_lambda_b.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_r6c_c4_opl import LIFTS, PKL, _within  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "calibration", "fg_r6c_c4_lambda_b.json")
IDENT = os.path.join(ROOT, "calibration", "fg_r6c_c4_lambda_ident.json")
WK = 52.1775
C_GRID = (4.0, 8.0, 13.0, 26.0, 39.0, 52.0, 78.0, 104.0, 156.0, 208.0)
HUGHES_R = {("M", "bench"): 0.12, ("F", "bench"): 0.02, ("M", "squat"): 0.14, ("F", "squat"): 0.14, ("M", "deadlift"): 0.14, ("F", "deadlift"): 0.14}
COLS = ["ltm", "ltmZ", "t", "W"]


class Shape:
    """lambda(a) with mean over ages 46-64 equal to lam_H (times a size factor)."""

    def __init__(self, kind, lam_h, size=1.0):
        self.kind, self.lam_h, self.size = kind, lam_h, size
        if kind == "lin30":
            self.k = lam_h / 25.0          # mean of (a - 30) over [46, 64] = 25
        elif kind == "lin40":
            self.k = lam_h / 15.0          # mean of (a - 40) over [46, 64] = 15
        elif kind != "step30":
            raise ValueError(kind)

    def lam(self, a):
        if self.kind == "lin30":
            v = self.k * max(a - 30.0, 0.0)
        elif self.kind == "lin40":
            v = self.k * max(a - 40.0, 0.0)
        else:
            v = self.lam_h if a > 30.0 else 0.0
        return self.size * v

    def integral(self, a0, a1):
        """int_{a0}^{a1} lambda(a) da (vectorised)."""
        if self.kind in ("lin30", "lin40"):
            K = 30.0 if self.kind == "lin30" else 40.0
            v = self.k * (np.maximum(a1 - K, 0.0) ** 2 - np.maximum(a0 - K, 0.0) ** 2) / 2.0
        else:
            v = self.lam_h * (np.maximum(a1 - 30.0, 0.0) - np.maximum(a0 - 30.0, 0.0))
        return self.size * v


def fit(x, c, shape):
    t = x.t_wk.to_numpy(float) / WK
    a0 = x.age0.to_numpy(float)
    ltm = np.log1p(x.t_wk.to_numpy(float) / c)
    Z = (a0 - 40.0) / 10.0
    d = pd.DataFrame({"Name": x.Name.values, "y": x.y.to_numpy(float) + shape.integral(a0, a0 + t), "ltm": ltm, "ltmZ": ltm * Z, "t": t,
                      "W": x.W.to_numpy(float)})
    X, Y = _within(d, COLS, "y")
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ Y)
    e = Y - X @ b
    names = d["Name"].to_numpy()
    order = np.argsort(names, kind="stable")
    Xs, es, ns = X[order], e[order], names[order]
    cut = np.flatnonzero(ns[1:] != ns[:-1]) + 1
    meat = np.zeros((len(COLS), len(COLS)))
    for Xi, ei in zip(np.split(Xs, cut), np.split(es, cut)):
        s = Xi.T @ ei
        meat += np.outer(s, s)
    G = len(cut) + 1
    inv = np.linalg.inv(XtX)
    V = inv @ meat @ inv * G / (G - 1)
    return dict(b=dict(zip(COLS, b.tolist())), se=dict(zip(COLS, np.sqrt(np.diag(V)).tolist())), V=V, rss=float(e @ e), n=len(Y), G=G)


def beta_train(f, age):
    Z = (age - 40.0) / 10.0
    g = np.array([1.0, Z, 0.0, 0.0])
    return float(f["b"]["ltm"] + f["b"]["ltmZ"] * Z), float(math.sqrt(g @ f["V"] @ g))


def impact(f, c, age, shape):
    bt, _ = beta_train(f, age)
    lam_int = float(shape.integral(np.array([age]), np.array([age + 1.0]))[0])
    tr = bt * math.log1p(WK / c) + f["b"]["t"] - lam_int
    return dict(trained_pct=100 * (math.exp(tr) - 1), untrained_pct=100 * (math.exp(-lam_int) - 1))


def run_cell(x, shape):
    prof = {str(c): fit(x, c, shape)["rss"] for c in C_GRID}
    n = len(x)
    rmin = min(prof.values())
    cb = float(min(prof, key=prof.get))
    cset = [float(k) for k, v in prof.items() if n * math.log(v / rmin) <= 3.84]
    f = fit(x, cb, shape)
    bt = {str(a): dict(zip(("beta", "se"), beta_train(f, a))) for a in (20, 30, 45, 60)}
    d0 = f["b"]["t"]
    tstar = {a: (v["beta"] / abs(d0) - cb / WK if d0 < 0 else None) for a, v in bt.items()}
    return dict(c_best=cb, c_interval_set=cset, c_profile_rss=prof, coef=f["b"], se=f["se"], n_rows=f["n"], n_lifters=f["G"],
                beta_train=bt, beta_train_all_positive=all(v["beta"] > 0 for v in bt.values()), T_star_years=tstar,
                impact_52wk={str(a): impact(f, cb, a, shape) for a in (30, 45, 60)},
                lambda_pct_per_year={str(a): 100 * shape.lam(a) for a in (30, 35, 45, 55, 64)})


def main():
    d = pd.read_pickle(PKL)
    ident = json.load(open(IDENT))
    out = dict(prereg="docs/fg_reset_001_r6c_c4_lambda_b_prereg.md", source="Hughes et al. 2001 J Gerontol A 56:B209 (abstract)",
               model="ln y + Lambda = a_i + (b0 + b1 Z) ln(1+t/c) + d0 t + g W; lifter FE; clustered SE", results={})
    for sex in ("M", "F"):
        for lift, col in LIFTS.items():
            key = f"{sex}_{lift}"
            x = d[(d.Sex == sex) & (d[col] > 0)].copy()
            x["y"] = np.log(x[col].astype(float))
            x["W"] = x.BodyweightKg.astype(float)
            lam_h = -math.log(1.0 - HUGHES_R[(sex, lift)]) / 10.0
            res = dict(lambda_H=lam_h, main=run_cell(x, Shape("lin30", lam_h)))
            res["sens"] = {"S1_step30": run_cell(x, Shape("step30", lam_h)), "S2_lin40": run_cell(x, Shape("lin40", lam_h)),
                           "size_x0.5": run_cell(x, Shape("lin30", lam_h, 0.5)), "size_x1.5": run_cell(x, Shape("lin30", lam_h, 1.5))}
            rows = ident[f"{key}|b1_0"]
            a_best = min(rows, key=lambda r: r["rss"])
            res["option_A_b1_0"] = dict(c_best=a_best["c"], lam45_pct=100 * a_best["lam45"], lam60_pct=100 * a_best["lam60"])
            out["results"][key] = res
            m = res["main"]
            print(key, "c", m["c_best"], m["c_interval_set"], "beta", {a: round(v["beta"], 4) for a, v in m["beta_train"].items()},
                  "d0", round(m["coef"]["t"], 4), "52wk", {a: (round(v["trained_pct"], 1), round(v["untrained_pct"], 1)) for a, v in m["impact_52wk"].items()},
                  "sens c", {k: v["c_best"] for k, v in res["sens"].items()}, flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
