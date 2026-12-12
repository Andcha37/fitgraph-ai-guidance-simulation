"""Synthetic tests for the strength module (no external data needed)."""
import math
import sys
import unittest
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import strength_model as sm  # noqa: E402


def sp_synth():
    lifts = {}
    for l in sm.LIFTS:
        lifts[l] = {"1": {"a": 1.5, "b": 0.6, "sigma": 0.3, "age_adj": {"18-24": 0.0, "25-34": 0.02, "35-44": 0.03, "45-54": 0.0}},
                    "2": {"a": 2.8, "b": 0.2, "sigma": 0.3, "age_adj": {"18-24": 0.0, "25-34": 0.0, "35-44": -0.02}}}
    R = [[1, .6, .5], [.6, 1, .7], [.5, .7, 1]]
    return {"marginals": {"lifts": lifts}, "dependence": {"by_sex": {"1": {"resid_corr": R}, "2": {"resid_corr": R}}}}


class StrengthTests(unittest.TestCase):
    def test_lognormal_quantile_fit_recovers_parameters(self):
        mu, s = math.log(70), 0.4
        row = pd.Series({k: math.exp(mu + s * NormalDist().inv_cdf(p)) for k, p in sm.PCT.items()})
        f = sm.fit_lognormal_quantiles(row)
        self.assertAlmostEqual(f["mu"], mu, places=8)
        self.assertAlmostEqual(f["sigma"], s, places=8)
        self.assertLess(f["max_rel_err"], 1e-9)

    def test_age_extrapolation_flag(self):
        p = sp_synth()["marginals"]["lifts"]["bench"]["2"]
        self.assertEqual(sm.age_adjust(p, 30), (0.0, False))
        adj, ex = sm.age_adjust(p, 60)
        self.assertTrue(ex)
        self.assertEqual(adj, -0.02)

    def test_add_strength_bounds_reproducible_and_correlated(self):
        rng = np.random.default_rng(0)
        pop = pd.DataFrame({"sex": rng.choice([1, 2], 3000), "age": rng.integers(18, 65, 3000),
                            "HE_wt": rng.normal(70, 12, 3000).clip(40, 140)})
        a, m = sm.add_strength(pop, sp_synth(), 3)
        b, _ = sm.add_strength(pop, sp_synth(), 3)
        pd.testing.assert_frame_equal(a, b)
        r = a.e1RM_bench / a.HE_wt
        self.assertTrue(r.between(0.1, 2.5).all())
        self.assertTrue((a[["e1RM_bench", "e1RM_squat", "e1RM_deadlift"]] > 0).all().all())
        c = np.corrcoef(np.log(a.loc[a.sex == 1, ["e1RM_squat", "e1RM_deadlift"]]).T)[0, 1]
        self.assertGreater(c, 0.3)
        self.assertEqual(int(a.strength_age_extrapolated.sum()),
                         int(((pop.sex == 1) & (pop.age > 54)).sum() + ((pop.sex == 2) & (pop.age > 44)).sum()))


if __name__ == "__main__":
    unittest.main()
