import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from physiology_hall import KCAL, CARB_KJ_PER_G, make_baseline, simulate as hall_simulate
from physiology_coupled import log_time_step
from coupled_system import (CoupledModel, StrengthParams, rhs, simulate, strength_day_step, hall_equilibrium,
                            forbes_invariant_residual)
from energy_baseline import faucon_ecf, initial_baseline, intake_schedule
from validity_guard import check_trajectory, world_summary
from calibration import identifiability, multistart
import behaviour_joint as bj
import strength_eval as se


def sample():
    return make_baseline(F0=20, G0=0.5, ECF0=14, BW0=80, EI_b=2500 * KCAL, CI_b=300 * CARB_KJ_PER_G, delta=40)


SP = StrengthParams(b=[8.0, 12.0, 14.0], c=[1.0, 1.0, 1.0])


class CoupledSystem(unittest.TestCase):
    def test_forbes_invariant_short(self):
        b = sample()
        s = hall_simulate(b, lambda d: dict(EI=2100 * KCAL, CI=240 * CARB_KJ_PER_G), 200, rtol=1e-10, atol=1e-12)
        self.assertLess(np.max(np.abs(forbes_invariant_residual(s["x"], b))), 1e-8)

    def test_equilibrium_is_fixed_point(self):
        b = sample()
        EI, CI = 2300 * KCAL, 270 * CARB_KJ_PER_G
        eq = hall_equilibrium(b, EI, CI)
        m = CoupledModel(base=b, strength=SP, r_M=0.6)
        x = np.array([eq["F"], eq["L"], eq["G"], eq["ECF"], eq["AT"], 80, 100, 120, 0, 0, 0])
        dx = rhs(0.0, x, dict(EI=EI, CI=CI), m)
        np.testing.assert_allclose(dx[:5], 0.0, atol=1e-10)

    def test_equilibrium_at_baseline_input(self):
        b = sample()
        eq = hall_equilibrium(b, b.EI_b, b.CI_b)
        self.assertAlmostEqual(eq["W"], 80.0, places=8)

    def test_log_step_matches_day_step(self):
        S, T = np.array([80.0, 100, 120]), np.array([2.0, 0.0, 5.0])
        g = np.array([3.5, 0.0, 7.0])
        a = log_time_step(S, T, SP.b, g / 7.0, dT=1.0, t_offset=1.0)
        b = strength_day_step(S, T, g, np.zeros(3), SP)
        np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-12)

    def test_no_exposure_no_growth(self):
        Sn, Tn = strength_day_step(np.array([80.0, 100, 120]), np.ones(3), np.zeros(3), np.zeros(3), SP)
        np.testing.assert_array_equal(Sn, [80, 100, 120])

    def test_units_week(self):
        b = sample()
        m = CoupledModel(base=b, strength=SP, r_M=0.6)
        s = simulate(m, m.x0([80, 100, 120]), lambda d: dict(EI=b.EI_b, CI=b.CI_b, g=np.ones(3)), 7)
        np.testing.assert_allclose(s["X"][7, m.iT], 1.0, atol=1e-10)

    def test_extended_reduces_and_conserves(self):
        b = sample()
        m = CoupledModel(base=b, strength=SP, extended=True, r_M=0.6)
        x0 = m.x0([80, 100, 120])
        u = lambda d: dict(EI=2600 * KCAL, CI=320 * CARB_KJ_PER_G, H=0.003, g=np.ones(3))
        s = simulate(m, x0, u, 30)
        _, r = rhs(0.0, s["X"][-1], u(0), m, full=True)
        self.assertLess(abs(r["energy_residual"]), 1e-8)
        s0 = simulate(m, x0, lambda d: dict(EI=2600 * KCAL, CI=320 * CARB_KJ_PER_G), 30)
        np.testing.assert_allclose(s0["X"][:, 5] / s0["X"][:, 1], 0.6, atol=1e-9)

    def test_negative_exposure_rejected(self):
        b = sample()
        m = CoupledModel(base=b, strength=SP, r_M=0.6)
        with self.assertRaises(ValueError):
            rhs(0.0, m.x0([80, 100, 120]), dict(EI=b.EI_b, CI=b.CI_b, g=np.array([-1.0, 0, 0])), m)


class EnergyAndGuard(unittest.TestCase):
    def test_faucon_hand(self):
        self.assertAlmostEqual(float(faucon_ecf(True, 80, 175, 30)), -2.6631 + 0.1393 * 80 + 0.0455 * 175 + 0.0125 * 30, places=12)
        self.assertAlmostEqual(float(faucon_ecf(False, 55, 160, 25)), -3.3407 + 0.1393 * 55 + 0.0455 * 160 + 0.0125 * 25, places=12)

    def test_balance_and_no_double_count(self):
        b, info = initial_baseline(False, 60.0, 162.0, 40.0, F0=18.0, pal_base=1.5, carb_share=0.6)
        m = CoupledModel(base=b, strength=SP, r_M=0.5)
        dx, r = rhs(0.0, m.x0([40, 60, 80]), dict(EI=b.EI_b, CI=b.CI_b), m, full=True)
        np.testing.assert_allclose(dx[:5], 0.0, atol=1e-12)
        _, r2 = rhs(0.0, m.x0([40, 60, 80]), dict(EI=b.EI_b, CI=b.CI_b, E_ex=800.0), m, full=True)
        self.assertAlmostEqual(r2["EE"] - r["EE"], 800.0 / (1 + r["q"]), places=8)

    def test_imbalance_schedule(self):
        b, _ = initial_baseline(True, 80.0, 178.0, 30.0, F0=16.0, pal_base=1.6, carb_share=0.5)
        u = intake_schedule(b, "imbalance", dEI=-1000.0)(5)
        self.assertAlmostEqual(u["EI"], b.EI_b - 1000.0)
        with self.assertRaises(ValueError):
            intake_schedule(b, "usual_single_day")

    def test_guard_reports_without_changing(self):
        W = np.linspace(80, 60, 400)
        F = np.linspace(15, 1.0, 400)
        ECF = np.full(400, 15.0)
        F0, W0 = F.copy(), W.copy()
        g = check_trajectory(F, W, ECF, True, 1.80)
        self.assertFalse(g["valid"])
        self.assertEqual(g["cause"], "fat_fraction_low")
        np.testing.assert_array_equal(F, F0)
        np.testing.assert_array_equal(W, W0)
        s = world_summary([g, dict(valid=True, first_exit_day=None, cause=None, value=None, all={})])
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["exit_rate"], 0.5)


class Calibration(unittest.TestCase):
    def test_identifiability_detects_rank_deficiency(self):
        J = np.array([[1.0, 2.0], [2.0, 4.0]])
        r = identifiability(J)
        self.assertEqual(r["rank"], 1)
        self.assertFalse(r["locally_identified"])
        r2 = identifiability(np.array([[1.0, 2.0]]))
        self.assertEqual(r2["rank"], 1)
        self.assertEqual(r2["cond"], float("inf"))

    def test_multistart_linear(self):
        A = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        y = A @ np.array([1.5, -0.5])
        best, ms = multistart(lambda th: A @ th - y, [-5, -5], [5, 5], n=8, seed=0)
        np.testing.assert_allclose(best.x, [1.5, -0.5], atol=1e-8)
        self.assertEqual(ms["share_at_best"], 1.0)


class Behaviour(unittest.TestCase):
    def test_response_normalised(self):
        p = bj.response_probs(bj.BehaviourParams(), 0)
        self.assertAlmostEqual(p.sum(), 1.0, places=14)
        self.assertAlmostEqual(p[3], 1 - 0.275 - 0.448 - 0.102, places=14)

    def test_B_without_guidance_equals_A(self):
        plan = bj.weekly_plan(42, 3)
        a = bj.simulate_person(bj.PersonStreams.make(5, 3, 42), 42, plan, world="A")
        b = bj.simulate_person(bj.PersonStreams.make(5, 3, 42), 42, plan, world="B", guidance_on=False)
        self.assertEqual(a, b)

    def test_guidance_never_removes_a_session(self):
        plan = bj.weekly_plan(42, 4)
        for i in range(20):
            a = bj.simulate_person(bj.PersonStreams.make(9, i, 42), 42, plan, world="A")
            b = bj.simulate_person(bj.PersonStreams.make(9, i, 42), 42, plan, world="B")
            # identical until the first guidance-executed session; afterwards histories may diverge
            first = next((t for t, v in enumerate(b["executed_by_guidance"]) if v), None)
            upto = 42 if first is None else first
            self.assertEqual(a["trained"][:upto], b["trained"][:upto])


class EvalProtocol(unittest.TestCase):
    def test_load_choice_ignores_latent(self):
        h = dict(standard=[(0, 120.0)])
        a = se.standardized_test(100.0, 0.0, "deadlift", h, "M", 80, 91)
        b = se.standardized_test(160.0, 0.0, "deadlift", h, "M", 80, 91)
        self.assertEqual(a["attempts"][0][0], b["attempts"][0][0])
        self.assertTrue(a["eval_only"])

    def test_ramp_without_history_reaches_window(self):
        t = se.standardized_test(100.0, 0.0, "bench", dict(), "M", 80.0, 0)
        self.assertEqual(t["ref_source"], "bodyweight_ramp")
        self.assertIsNotNone(t["standard_e1RM"])

    def test_s03_reasons(self):
        self.assertEqual(se.s03_week([])["reason"], "no_sets")
        self.assertEqual(se.s03_week([dict(set_type="warmup", weight_kg=40, reps=5)])["reason"], "warmup_only")
        self.assertEqual(se.s03_week([dict(set_type="working", weight_kg=60, reps=12)])["reason"], "reps_gt_10")
        self.assertAlmostEqual(se.s03_week([dict(set_type="working", weight_kg=60, reps=5)])["s03_e1RM"], 70.0)



class LatellaCoding(unittest.TestCase):
    def test_c1_equals_log_time_plus_one(self):
        import pandas as pd
        import calib_latella_replication as L
        x = pd.DataFrame(dict(time=[1.0, 2.0, 53.0, 885.0], age_t0=[25.0] * 4, BodyweightKg=[80.0] * 4))
        z = L.design(x, 1.0, dict(age=25.0, bw=80.0))
        np.testing.assert_allclose(z["ltm"].to_numpy(), np.log(x.time.to_numpy()), rtol=0, atol=1e-15)
        z52 = L.design(x, 52.0, dict(age=25.0, bw=80.0))
        self.assertEqual(float(z52["ltm"].iloc[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
