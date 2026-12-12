"""Synthetic tests for smm_model (no real coefficients: the numbers below are made up for testing)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import smm_model as sm  # noqa: E402


def pop(n=500, seed=0):
    r = np.random.default_rng(seed)
    w = r.normal(70, 10, n)
    ffm = w * r.uniform(0.6, 0.85, n)
    return pd.DataFrame({"sex": r.choice([1, 2], n), "age": r.integers(18, 65, n), "HE_ht": r.normal(168, 8, n),
                         "HE_wt": w, "FFM": ffm, "ALM": ffm * 0.42})


FAKE = {"equation": {"verified_from_primary_text": True, "coef": {"const": -1.0, "alst": 1.1, "age": -0.02, "sex": 0.5},
                     "see_kg": 1.5, "units": "kg", "sex_coding": {"1": 1, "2": 0}, "age_range": [18, 80], "bmi_max": 35,
                     "equation_label": "TEST ONLY"},
        "link_bia_to_dxa": {"verified": True, "age_range": [40, 64], "resid_sd": 0.8,
                            "coef": {"1": {"const": 0.5, "alm": 0.95}, "2": {"const": 0.3, "alm": 0.97}}}}


class SMMTests(unittest.TestCase):
    def test_blocked_by_default_never_substitutes(self):
        out, meta = sm.add_smm(pop(), None, 1)
        self.assertEqual(meta["status"], "BLOCKED")
        self.assertTrue(out.SMM_kg.isna().all() and out.SMM_pct.isna().all())
        self.assertFalse((out.SMM_kg == out.FFM).any() or (out.SMM_kg == out.ALM).any())
        st = sm.status_report()
        self.assertEqual(sm.blocked_reason({"equation": st["equation"], "link_bia_to_dxa": st["link_bia_to_dxa"]}),
                         "blocked: primary-text SMM equation not verified")

    def test_incomplete_record_blocked(self):
        bad = {"equation": {"verified_from_primary_text": True, "coef": {"alst": 1.0}}, "link_bia_to_dxa": {"verified": True}}
        self.assertTrue(sm.blocked_reason(bad).startswith("blocked: equation record incomplete"))

    def test_equation_machinery_units_and_sex_coding(self):
        v = sm.smm_from_alst(FAKE["equation"], np.array([20.0, 20.0]), np.array([40, 40]), np.array([1, 2]))
        np.testing.assert_allclose(v, [-1 + 22 - 0.8 + 0.5, -1 + 22 - 0.8])

    def test_constraints_and_range(self):
        out, meta = sm.add_smm(pop(), FAKE, 3)
        g = out[out.SMM_kg.notna()]
        self.assertTrue(((g.SMM_kg > 0) & (g.SMM_kg <= g.FFM + 0.01)).all())
        np.testing.assert_allclose(g.SMM_pct, 100 * g.SMM_kg / g.HE_wt, atol=0.02)
        self.assertTrue(out.loc[~out.age.between(40, 64), "SMM_kg"].isna().all())   # link not validated for 18-39
        self.assertEqual(meta["status"], "GENERATED")

    def test_link_fit_recovers_coefficients(self):
        r = np.random.default_rng(5)
        n = 2000
        d = pd.DataFrame({"sex": r.choice([1, 2], n), "ALM": r.normal(20, 4, n), "wt": r.uniform(1, 3, n), "psu": r.integers(0, 60, n)})
        d["ALST"] = 1.0 + 0.9 * d.ALM + r.normal(0, 0.7, n)
        f = sm.fit_bia_dxa_link(d)
        for s in ("1", "2"):
            self.assertAlmostEqual(f[s]["alm"], 0.9, delta=0.03)
            self.assertAlmostEqual(f[s]["cv_rmse"], 0.7, delta=0.06)


if __name__ == "__main__":
    unittest.main()
