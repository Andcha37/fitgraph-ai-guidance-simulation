"""FG-P3-004 / FG-P4-002 / FG-P5-001 unit tests (synthetic inputs only)."""
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import behaviour_v2 as bv  # noqa: E402
import system_v3 as s3  # noqa: E402


class StrengthExact(unittest.TestCase):
    def test_day_steps_match_exact_solution(self):
        beta, c, S0 = np.array([.0632, .0575, .0535]), np.array([52., 26., 52.]), np.array([100., 140., 180.])
        S, T = S0.copy(), np.zeros(3)
        for _ in range(364):
            S, T = s3.strength_day_step_log(S, T, np.ones(3), beta, c)
        self.assertTrue(np.allclose(S, s3.exact_log_strength(S0, 0, T, beta, c), rtol=1e-10))

    def test_linearisation_underestimates(self):
        ex = s3.exact_log_strength(100.0, 0, 52, .0912, 26)
        lin = s3.linearised_strength(100.0, 0, 52, .0912, 26)
        self.assertGreater(ex, lin)

    def test_scale_tags_enforced(self):
        with self.assertRaises(ValueError):
            s3.StrengthLog(beta=np.ones(3), c=np.ones(3), scale="kg")
        with self.assertRaises(ValueError):
            s3.StrengthKg(b=np.ones(3), c=np.ones(3), scale="log")


class DoseShapes(unittest.TestCase):
    def test_normalisation(self):
        for V_ref in (3.0, 6.0, 12.0):
            self.assertAlmostEqual(float(s3.dose_strength(V_ref, V_ref)), 1.0, places=12)
            self.assertEqual(float(s3.dose_strength(0.0, V_ref)), 0.0)
        self.assertAlmostEqual(float(s3.dose_smm(10.0, 10.0)), 1.0, places=12)
        self.assertEqual(float(s3.dose_smm(0.0, 10.0)), 0.0)

    def test_monotone_and_domain(self):
        v = np.linspace(0, 40, 200)
        self.assertTrue(np.all(np.diff(s3.dose_strength(v, 6.0)) > 0))
        self.assertTrue(np.all(np.diff(s3.dose_smm(v, 10.0)) > 0))
        with self.assertRaises(ValueError):
            s3.dose_strength(-1.0, 6.0)


class SMMAccretion(unittest.TestCase):
    def test_calibration_and_52_week_values(self):
        for tau, want in ((8, 1.52), (26, 2.89), (52, 3.84)):
            k = s3.k_M_from_target(tau)
            self.assertAlmostEqual(float(s3.delta_M_H(10.5, tau, k)), 1.11, places=10)
            self.assertAlmostEqual(float(s3.delta_M_H(52, tau, k)), want, delta=0.01)


class CRNAndKernels(unittest.TestCase):
    def test_crn_independent_of_draw_order(self):
        a, b = bv.CRN(5, 1), bv.CRN(5, 1)
        x = [a.u("exec", d) for d in range(20)]
        _ = [b.u("other", d) for d in range(33)]
        self.assertEqual(x, [b.u("exec", d) for d in range(20)])
        self.assertNotEqual(bv.CRN(5, 1).u("exec", 0), bv.CRN(5, 2).u("exec", 0))

    def test_decision_probs_normalised(self):
        for h in (0.0, 0.05, 0.3):
            for n in (0, 5, 200):
                p = bv.decision_probs(bv.BehaviourParamsV2(habituation=h), n)
                self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
                self.assertTrue(np.all(p >= 0))

    def test_scenarios_defined(self):
        for s in ("null", "low", "mid", "high", "habituation", "inappropriate"):
            self.assertIsInstance(bv.params_for(s), bv.BehaviourParamsV2)


@unittest.skipUnless((ROOT / "results" / "p3_003" / "opl_mixed_model.json").exists(), "local OPL fit not present")
class PilotIdentity(unittest.TestCase):
    """B1 (null scenario: A and B identical) and B2 (guidance off) on a 28-day horizon."""

    @classmethod
    def setUpClass(cls):
        import pilot_engine as pe
        cls.pe = pe
        cls.opl = json.load(open(pe.OPL))["fits"]
        cls.lat = json.load(open(pe.LAT))
        cls.pop = pe.demo_population(2, 7)
        cls.zr = pe.residual_ranks(cls.pop, cls.opl)

    def _person(self, beh):
        pe = self.pe
        P, _ = pe.setup_person(self.pop.iloc[0].to_dict(), 0, pe.PhysioConfig(), bv.params_for(beh), 7, self.zr[0], self.opl, self.lat)
        self.assertIsNotNone(P)
        return P

    def test_null_scenario_worlds_identical(self):
        pe = self.pe
        P = self._person("null")
        A = pe.simulate_world(P, 0, "A", bv.params_for("null"), pe.PhysioConfig(), 7, days=28)
        B = pe.simulate_world(P, 0, "B", bv.params_for("null"), pe.PhysioConfig(), 7, days=28)
        self.assertEqual(A["traj_hash"], B["traj_hash"])

    def test_guidance_off_equals_A(self):
        pe = self.pe
        P = self._person("mid")
        A = pe.simulate_world(P, 0, "A", bv.params_for("mid"), pe.PhysioConfig(), 7, days=28)
        B = pe.simulate_world(P, 0, "B", bv.params_for("mid"), pe.PhysioConfig(), 7, days=28, guidance_on=False)
        self.assertEqual(A["traj_hash"], B["traj_hash"])
        self.assertLess(A["leak_max_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
