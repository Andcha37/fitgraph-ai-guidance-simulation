"""Synthetic tests for fitgraph_knhanes_popfit_v2 (no KNHANES data)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fitgraph_knhanes_popfit_v2 as pf  # noqa: E402


def frame(year, n, rng, effect=1.0):
    sex = rng.choice([1, 2], n)
    age = rng.integers(18, 65, n)
    h = np.where(sex == 1, 173, 160) + rng.normal(0, 6, n)
    lw = np.log(np.where(sex == 1, 74, 58)) + 0.01 * (h - 165) + rng.normal(0, 0.15, n)
    pbf = np.where(sex == 1, 22, 31) + rng.normal(0, 5, n)
    eta = np.column_stack([np.zeros(n)] + [effect * (k * 0.1) * (-(pbf - 25) / 5) + rng.normal(0, 0.01, n) for k in range(1, 5)])
    p = np.exp(eta) / np.exp(eta).sum(1, keepdims=True)
    be5 = np.array([pf.CATS[rng.choice(5, p=pi)] for pi in p])
    return pd.DataFrame({"year": int(year), "sex": sex, "age": age, "HE_ht": h, "HE_wt": np.exp(lw), "BIA_PBF": pbf, "BE5_1": be5,
                         "wt_bia": rng.uniform(1, 2, n), "wt_itvex": rng.uniform(1, 2, n), "psu": rng.integers(0, 192, n).astype(str),
                         "pop": True, "bia_ok": True})


class PopfitTests(unittest.TestCase):
    def test_mnl_recovers_probabilities(self):
        rng = np.random.default_rng(0)
        n = 6000
        X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
        Btrue = np.array([[0.2, -0.3, 0.1, 0.0], [0.5, 0.2, -0.4, 0.3], [0.0, 0.3, 0.2, -0.2]])
        P = pf.mnl_prob(X, Btrue)
        y = np.array([pf.CATS[rng.choice(5, p=pi)] for pi in P])
        B = pf.mnl_fit(X, y, np.ones(n))
        np.testing.assert_allclose(B, Btrue, atol=0.15)
        self.assertLess(pf.wlogloss(pf.mnl_prob(X, B), y, np.ones(n)), pf.wlogloss(np.full((n, 5), .2), y, np.ones(n)))

    def test_end_to_end_synthetic(self):
        rng = np.random.default_rng(1)
        frames = {y: frame(y, 3000, rng) for y in ("2022", "2023", "2024")}
        hw = {}
        for s in (1, 2):
            for lo, hi in pf.AGE10:
                d = pd.concat([frames["2022"], frames["2023"]])
                d = d[(d.sex == s) & d.age.between(lo, hi)]
                c = np.cov(np.vstack([d.HE_ht, np.log(d.HE_wt)]))
                hw[f"{s}|{lo}-{hi}"] = {"mean": [float(d.HE_ht.mean()), float(np.log(d.HE_wt).mean())], "cov": c.tolist()}
        rt = pf.d_rt(frames, 30)
        self.assertIn("adopt", rt)
        self.assertLess(rt["1"]["logloss_2023_model"], rt["1"]["logloss_2023_baseline"])   # a real PBF effect exists here
        w = pf.d_w(frames, {"hw": {"fit_2022_2023": hw}}, 30)
        self.assertIn("mean_abs_rel_err_p5_p95", w)
        cell = w["cells"]["1|18-29"]
        self.assertTrue(all(np.diff(list(cell["W_q"].values())) >= 0))
        self.assertLess(abs(cell["corr_H_logW"]["copula_sim"] - cell["corr_H_logW"]["data"]), 0.1)


if __name__ == "__main__":
    unittest.main()
