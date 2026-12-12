"""FG-RESET-001-R6-C C4: identification diagnostic of lambda(a) (found while running fg_r6c_c4_lambda.py, reported as a deviation).

For each sex x lift and c in {13, 26, 52, 104, 208} weeks: the pre-registered model with the age-varying training term (b1 free) and
the same model with a training gain equal at all ages (b1 = 0, Ahtiainen 2016 assumption). Reports within RSS, lambda(45), lambda(60)
and the training slope. Aggregates only.

  py -3.13 src/fg_r6c_c4_lambda_ident.py  -> calibration/fg_r6c_c4_lambda_ident.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r6c_c4_lambda as L  # noqa: E402
from fg_r6c_c4_opl import LIFTS, PKL, _within  # noqa: E402

OUT = os.path.join(L.ROOT, "calibration", "fg_r6c_c4_lambda_ident.json")


def main():
    d = pd.read_pickle(PKL)
    out = {}
    for sex in "MF":
        for lift, col in LIFTS.items():
            x = d[(d.Sex == sex) & (d[col] > 0)].copy()
            x["y"] = np.log(x[col].astype(float))
            x["W"] = x.BodyweightKg.astype(float)
            for b1 in (True, False):
                rows = []
                for c in (13.0, 26.0, 52.0, 104.0, 208.0):
                    dd, cols = L.design(x, c, 30.0)
                    if not b1:
                        cols = [k for k in cols if k != "ltmZ"]
                    X, Y = _within(dd, cols, "y")
                    b = dict(zip(cols, np.linalg.lstsq(X, Y, rcond=None)[0]))
                    lam = lambda a: b["nQ1"] * max(a - 30, 0) + b["nQ2"] * max(a - 30, 0) ** 2  # noqa: E731
                    rows.append(dict(c=c, rss=float(((Y - X @ np.array([b[k] for k in cols])) ** 2).sum()), n=len(Y),
                                     lam45=float(lam(45)), lam60=float(lam(60)), b_ltm=float(b["ltm"]), b_ltmZ=float(b.get("ltmZ", 0.0))))
                out[f"{sex}_{lift}|{'b1_free' if b1 else 'b1_0'}"] = rows
                print(sex, lift, b1, [(r["c"], round(r["rss"], 1), round(100 * r["lam45"], 2), round(100 * r["lam60"], 2)) for r in rows], flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
