import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from physiology_hall import (KCAL, CARB_KJ_PER_G, HallParams, make_baseline, rates, simulate, x0, body_weight,
                             DomainError, check_domain)
from physiology_coupled import SMMMinimal, log_time_step, torres_hill_H
import observation_model as om

P = HallParams()


def sample():
    return make_baseline(F0=20, G0=0.5, ECF0=14, BW0=80, EI_b=2500 * KCAL, CI_b=300 * CARB_KJ_PER_G, delta=40)


class HallSystem(unittest.TestCase):
    def test_constants(self):
        self.assertAlmostEqual(P.C, 10.4 * 7600 / 39500, places=12)
        self.assertAlmostEqual(P.c_H, 815.6962025316456, places=9)

    def test_baseline_rule(self):
        b = sample()
        self.assertAlmostEqual(b.L0, 44.15, places=10)
        self.assertAlmostEqual(body_weight(b.F0, b.L0, b.G0, b.ECF0), 80.0, places=10)

    def test_equilibrium_at_baseline(self):
        b = sample()
        r = rates(x0(b), dict(EI=b.EI_b, CI=b.CI_b), b)
        np.testing.assert_allclose(r["dx"], 0.0, atol=1e-12)
        self.assertAlmostEqual(r["EE"], b.EI_b, places=8)

    def test_energy_identity_and_eq5(self):
        b = sample()
        for H in (0.0, 0.002):
            r = rates(np.array([18, 43, 0.4, 13.5, -50]), dict(EI=9000, CI=4000, H=H), b)
            self.assertLess(abs(r["energy_residual"]), 1e-8)
            self.assertLess(abs(r["eq5_residual"]), 1e-8)

    def test_v02_check_values(self):
        # Notion v0.2 §4.1 artificial-sample values (recomputed by hand there)
        b = sample()
        self.assertAlmostEqual(b.K, 2938.2, places=6)
        self.assertAlmostEqual(b.k_G, 20083.2, places=6)
        r = rates(x0(b), dict(EI=2200 * KCAL, CI=250 * CARB_KJ_PER_G), b)
        self.assertAlmostEqual(r["dx"][2], -0.04754545, places=8)
        self.assertAlmostEqual(r["dx"][3], -0.20703934, places=8)
        self.assertAlmostEqual(r["dx"][4], -12.552, places=8)
        self.assertAlmostEqual(r["B"], 10334.48, places=6)
        self.assertAlmostEqual(r["p"], 0.09095095, places=7)

    def test_H0_reduction(self):
        b = sample()
        u = lambda d: dict(EI=2200 * KCAL, CI=250 * CARB_KJ_PER_G)
        a = simulate(b, u, 20)
        c = simulate(b, lambda d: dict(u(d), H=0.0), 20)
        np.testing.assert_array_equal(a["x"], c["x"])

    def test_integral_closure(self):
        b = sample()
        s = simulate(b, lambda d: dict(EI=(2200 if d % 2 else 2700) * KCAL, CI=250 * CARB_KJ_PER_G, H=0.001), 30)
        self.assertLess(abs(s["integral_energy_closure_kj"]), 1e-3)

    def test_domain_not_clipped(self):
        with self.assertRaises(DomainError):
            check_domain(np.array([-0.1, 40, 0.5, 14, 0]), 3)
        with self.assertRaises(DomainError):
            check_domain(np.array([np.nan, 40, 0.5, 14, 0]), 3)

    def test_ci_b_zero_rejected(self):
        with self.assertRaises(ValueError):
            make_baseline(F0=20, G0=0.5, ECF0=14, BW0=80, EI_b=10000, CI_b=0, delta=40)


class Gate2Candidates(unittest.TestCase):
    def test_smm_minimal(self):
        m = SMMMinimal.from_initial(30.0, 60.0)
        self.assertAlmostEqual(m.M(80.0, 20.0), 30.0)
        self.assertLessEqual(m.M(75.0, 18.0), 75.0 - 18.0)
        with self.assertRaises(ValueError):
            SMMMinimal.from_initial(70.0, 60.0)

    def test_log_time_no_singularity_and_no_growth_without_exposure(self):
        S = np.array([80.0, 100.0, 120.0])
        Sn, Tn = log_time_step(S, np.zeros(3), b=np.array([2.0, 3.0, 3.0]), g=np.ones(3))
        self.assertTrue(np.all(np.isfinite(Sn)) and np.all(Sn > S))
        S2, T2 = log_time_step(S, np.array([5.0, 5, 5]), b=np.array([2.0, 3, 3]), g=np.zeros(3))
        np.testing.assert_array_equal(S2, S)
        np.testing.assert_array_equal(T2, [5, 5, 5])

    def test_log_time_diminishing_returns(self):
        b = np.array([2.0, 2.0, 2.0])
        g1 = log_time_step(np.full(3, 100.0), np.zeros(3), b, np.ones(3))[0] - 100
        g2 = log_time_step(np.full(3, 100.0), np.full(3, 50.0), b, np.ones(3))[0] - 100
        self.assertTrue(np.all(g2 < g1))

    def test_torres_hill_is_bounded(self):
        for L in (30, 60, 66, 74, 90):
            h = torres_hill_H(L)
            self.assertTrue(0 <= h <= 0.25)


class Observation(unittest.TestCase):
    def test_table_points(self):
        self.assertAlmostEqual(om.reps_mean_sd(0.80, "squat")[0], 9.75, places=6)
        self.assertAlmostEqual(om.reps_mean_sd(0.80, "bench")[0], 8.82, places=6)
        self.assertAlmostEqual(om.reps_mean_sd(0.15, "deadlift")[1], 15.17, places=6)
        self.assertAlmostEqual(om.reps_mean_sd(1.0, "bench")[0], 1.0, places=9)
        self.assertEqual(om.reps_mean_sd(1.01, "bench"), (0.0, 0.0))
        with self.assertRaises(ValueError):
            om.reps_mean_sd(0.10, "squat")

    def test_monotone_in_load(self):
        loads = np.linspace(0.15, 1.0, 60)
        m = [om.reps_mean_sd(x, "bench")[0] for x in loads]
        self.assertTrue(all(a >= b for a, b in zip(m, m[1:])))

    def test_performed_reps(self):
        self.assertEqual(om.performed_reps(10, 12, 2), 10)
        self.assertEqual(om.performed_reps(10, 8, 2), 6)
        self.assertEqual(om.performed_reps(5, 1, 3), 0)

    def test_s03_rules(self):
        self.assertIsNone(om.weekly_best_e1rm([dict(set_type="warmup", weight_kg=60, reps=5)]))
        self.assertIsNone(om.weekly_best_e1rm([dict(set_type="working", weight_kg=None, reps=5)]))
        self.assertIsNone(om.weekly_best_e1rm([dict(set_type="working", weight_kg=60, reps=11)]))
        self.assertAlmostEqual(om.weekly_best_e1rm([dict(set_type="working", weight_kg=60, reps=5),
                                                    dict(set_type="working", weight_kg=70, reps=3)]), 77.0)

    def test_observed_e1rm_not_identical_to_latent(self):
        # generation via Nuzzo, evaluation via Epley: average person at 85% of S=100, RIR 0
        S = 100.0
        r = om.performed_reps(15, om.max_reps(0.85, "squat", 0.0), 0)
        self.assertEqual(r, 7)
        self.assertNotAlmostEqual(om.e1rm_epley(85.0, r), S, places=3)
        # at 75% the average person reaches 12 reps -> excluded by S03 (1..10) -> no observation
        r75 = om.performed_reps(15, om.max_reps(0.75, "squat", 0.0), 0)
        self.assertIsNone(om.e1rm_epley(75.0, r75))


if __name__ == "__main__":
    unittest.main()
