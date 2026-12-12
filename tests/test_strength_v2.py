"""Synthetic tests for strength_model_v2 (no external data)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import strength_model_v2 as s2  # noqa: E402


def cell(lo, q, n=500):
    q = np.array(q, float)
    sig = float(np.polyfit(s2.ZK, np.log(q), 1)[0])
    mu = float(np.polyfit(s2.ZK, np.log(q), 1)[1])
    return {"band": f"{lo}-{lo + 9} kg", "lo": lo, "hi": lo + 10, "mid": lo + 5, "n_users": n,
            "logq": np.log(q).tolist(), "status": s2.check_quantiles(q), "l1_mu": mu, "l1_sigma": max(sig, 1e-6), "l1_max_rel_err": 0.0}


def synth(R=None):
    R = R or [[1, .6, .5], [.6, 1, .7], [.5, .7, 1]]
    lifts = {}
    for l in s2.LIFTS:
        lifts[l] = {}
        for s, f in (("1", 1.0), ("2", 0.6)):
            lifts[l][s] = {"bw_cells": [cell(60, [50 * f, 60 * f, 75 * f, 90 * f]), cell(70, [55 * f, 66 * f, 80 * f, 95 * f]),
                                        cell(80, [60 * f, 70 * f, 70 * f, 100 * f])],   # tie between p50 and p75 in the last cell
                           "age_bands": [{"band": "18-24", "lo": 18, "hi": 24, "g": 0.0}, {"band": "25-34", "lo": 25, "hi": 34, "g": 0.05},
                                         {"band": "35-44", "lo": 35, "hi": 44, "g": 0.03}],
                           "sex_logq": np.log([55 * f, 66 * f, 80 * f, 95 * f]).tolist()}
    l0 = {l: {s: {"a": 1.0, "b": 0.7, "sigma": 0.3, "bw_range_kg": (60, 89)} for s in ("1", "2")} for l in s2.LIFTS}
    dep = {s: {"R_normal_score": R} for s in ("1", "2")}
    return {"marginals": {"lifts": lifts}, "dependence": {"by_sex": dep}, "l0": {"marginals": {"lifts": l0}}}


class QTests(unittest.TestCase):
    def test_knots_reproduced_and_monotone(self):
        sp = synth()
        p = sp["marginals"]["lifts"]["bench"]["1"]
        for c in p["bw_cells"]:
            knots, mu, sig, bx = s2._interp_cells(p["bw_cells"], np.array([c["mid"]] * 4, float))
            v = s2.q_logvalue(knots, sig, s2.ZK.copy(), "T1")
            np.testing.assert_allclose(v, c["logq"], atol=1e-12)
            self.assertFalse(bx.any())
        z = np.linspace(-4, 4, 401)
        for tail in ("T1", "T2"):
            kn, mu, sig, _ = s2._interp_cells(p["bw_cells"], np.full(len(z), 77.0))
            v = s2.q_logvalue(kn, sig, z, tail)
            self.assertTrue(np.all(np.diff(v) >= -1e-12), tail)

    def test_tie_is_preserved_flat(self):
        p = synth()["marginals"]["lifts"]["bench"]["1"]
        kn, mu, sig, _ = s2._interp_cells(p["bw_cells"], np.full(3, 85.0))
        z = np.array([s2.ZK[1], (s2.ZK[1] + s2.ZK[2]) / 2, s2.ZK[2]])
        v = s2.q_logvalue(kn, sig, z, "T1")
        self.assertAlmostEqual(v[0], v[2])
        self.assertAlmostEqual(v[1], v[0])
        self.assertEqual(s2.check_quantiles(np.array([1, 2, 2, 3.0])), "ties")
        self.assertEqual(s2.check_quantiles(np.array([1, 3, 2, 3.0])), "non_monotone")

    def test_bw_extrapolation_flag(self):
        p = synth()["marginals"]["lifts"]["bench"]["1"]
        _, _, _, bx = s2._interp_cells(p["bw_cells"], np.array([55.0, 60.0, 89.9, 90.0, 120.0]))
        self.assertEqual(bx.tolist(), [True, False, False, True, True])

    def test_age_scenarios(self):
        p = synth()["marginals"]["lifts"]["bench"]["1"]
        age = np.array([20, 30, 40, 50, 60.0])
        g, ex = s2.age_g(p, age, "AGE_NEAREST")
        self.assertEqual(g.tolist(), [0.0, 0.05, 0.03, 0.03, 0.03])
        self.assertEqual(ex.tolist(), [False, False, False, True, True])
        g0, _ = s2.age_g(p, age, "AGE_ZERO")
        self.assertTrue((g0 == 0).all())
        gt, _ = s2.age_g(p, age, "AGE_TREND")
        slope = (0.03 - 0.05) / (39.5 - 29.5)
        self.assertAlmostEqual(gt[3], 0.03 + slope * 6)
        self.assertAlmostEqual(gt[4], 0.03 + slope * 16)


class CopulaAndRejectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 8000
        self.pop = pd.DataFrame({"sex": rng.choice([1, 2], n), "age": rng.integers(18, 65, n).astype(float),
                                 "HE_wt": rng.uniform(55, 95, n)})

    def test_marginals_preserved_across_lambda(self):
        sp = synth()
        a, _ = s2.add_strength_v2(self.pop, sp, 5, "Q_T1", 0.0)
        b, _ = s2.add_strength_v2(self.pop, sp, 5, "Q_T1", 1.0)
        for l in s2.LIFTS:
            qa = np.quantile(a[f"latent_e1rm_{l}_kg"], [.25, .5, .75])
            qb = np.quantile(b[f"latent_e1rm_{l}_kg"], [.25, .5, .75])
            np.testing.assert_allclose(qa, qb, rtol=0.03)
        c = np.corrcoef(np.log(b.loc[b.sex == 1, ["latent_e1rm_squat_kg", "latent_e1rm_deadlift_kg"]]).T)[0, 1]
        self.assertGreater(c, 0.4)

    def test_lambda_mixture_is_psd(self):
        sp = synth()
        for lam in (0, .5, .75, 1):
            self.assertGreater(np.linalg.eigvalsh(s2.corr_lambda(sp, 1, lam)).min(), 0)

    def test_reproducible_and_participation_unknown(self):
        sp = synth()
        a, m = s2.add_strength_v2(self.pop, sp, 9)
        b, _ = s2.add_strength_v2(self.pop, sp, 9)
        pd.testing.assert_frame_equal(a, b)
        for l in s2.LIFTS:
            self.assertTrue(a[f"exercise_participation_{l}"].isna().all())
            self.assertTrue(a[f"observed_e1rm_{l}_kg"].isna().all())
            self.assertFalse((a[f"observed_e1rm_{l}_kg"] == 0).any())
            r = a[f"latent_e1rm_{l}_kg"] / a.HE_wt
            self.assertTrue(r.between(*s2.BOUNDS[l]).all())
        self.assertEqual(len(a), len(self.pop))
        self.assertGreaterEqual(m["rejection_rate_per_person"], m["rejection_rate_per_proposal"])

    def test_rejection_cap_raises_instead_of_clipping(self):
        sp = synth()
        # bodyweight 10 kg makes every bench draw exceed 2.5 x BW -> must raise, not loop or clip
        bad = pd.DataFrame({"sex": [1], "age": [30.0], "HE_wt": [10.0]})
        with self.assertRaises(RuntimeError):
            s2.draw(sp, "Q_T1", bad.sex.to_numpy(), bad.age.to_numpy(), bad.HE_wt.to_numpy(), np.random.default_rng(0), max_draws=50)

    def test_invalid_model_name_fails(self):
        with self.assertRaises(ValueError):
            s2.add_strength_v2(self.pop.head(5), synth(), 1, "Q_T9")


if __name__ == "__main__":
    unittest.main()
