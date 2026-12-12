"""R6-C C4-RCT-A2 variant E in M07 (docs/fg_reset_001_r6c_c4_rct_a2_prereg.md section 7; adopted, results section 7)."""
import dataclasses
import json
import math
import os
import sys
import unittest

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import fg_r2_checks as c2  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
from fgm import m01_population as m01  # noqa: E402
from fgm import m06_physio_input as m06  # noqa: E402
from test_fg_r6c_c4 import integrate, lam_int  # noqa: E402

SEED = c2.SEED
_CACHE = {}


def person(min_age=45):
    if min_age not in _CACHE:
        sym, beh = fe.r6c4_reference(variant="E")
        for i in range(40):
            P, info = c2.setup(i, sym, beh, n=40)
            if P is not None and info["age"] >= min_age:
                R = fe.simulate_world(P, i, "0", sym, beh, SEED, days=7)
                _CACHE[min_age] = (P, info, dict(R["u_log"][0]), sym)
                break
    return _CACHE[min_age]


def f_E(m, T):
    return m.growth_A * (1.0 - math.exp(-m.growth_k * T))


class EParams(unittest.TestCase):
    def test_A_k_from_a2_json_only(self):
        P, info, _, _ = person()
        th = json.load(open(m01.A2_JSON))["forms"]["E"]["theta"]
        self.assertEqual(P["model"].c4, "E")
        self.assertAlmostEqual(P["model"].growth_A, math.exp(th["ln_A"]), places=14)
        self.assertAlmostEqual(P["model"].growth_k, math.exp(th["ln_k"]), places=14)
        self.assertNotIn("beta_tr", info)

    def test_lambda_is_option_b_main(self):
        P, info, _, _ = person()
        d = json.load(open(m01.C4_JSON))["results"]
        sk = "M" if info["sex"] == "M" else "F"
        for j, l in enumerate(fp.LIFTS):
            self.assertAlmostEqual(P["model"].lam_par[j], d[f"{sk}_{l}"]["lambda_H"] / 25.0, places=12)
        self.assertEqual(P["model"].lam_kind, "lin30")

    def test_bad_params_rejected(self):
        P, _, _, _ = person()
        with self.assertRaises(ValueError):
            dataclasses.replace(P["model"], growth_A=-0.1)


class EClosedForm(unittest.TestCase):
    def test_trained_52_weeks(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        g = (1.5, 0.5, 0.0)
        sol = integrate(m, x0, dict(u0, g=np.array(g), gM=0.0), 364.0)
        for j, gj in enumerate(g):
            want = f_E(m, gj * 52.0) - lam_int(m, j, 364.0)
            self.assertAlmostEqual(math.log(sol.y[fp.I_S, -1][j] / x0[fp.I_S][j]), want, delta=1e-6)

    def test_detraining_gain_decays_with_tau_S_and_T_stays_nonnegative(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        x1 = integrate(m, x0, dict(u0, g=np.array([3.0, 1.5, 0.5]), gM=0.0), 364.0).y[:, -1]
        s2 = solve_ivp(fp.rhs, (364.0, 364.0 + 3 * 364.0), x1, method="RK45", rtol=1e-10, atol=1e-12,
                       args=(dict(u0, g=np.zeros(3), gM=0.0), m), dense_output=True)
        self.assertTrue(s2.success)
        self.assertGreaterEqual(float(s2.y[fp.I_T].min()), 0.0)
        for t_end in (364.0 + 182.0, 364.0 + 3 * 364.0):
            x2 = s2.sol(t_end)
            for j in range(3):
                u1 = math.exp(f_E(m, x1[fp.I_T][j])) - 1.0
                uw = u1 * math.exp(-((t_end - 364.0) / 7.0) / m.tau_S)
                want = math.log((1 + uw) / (1 + u1)) - (lam_int(m, j, t_end) - lam_int(m, j, 364.0))
                self.assertAlmostEqual(math.log(x2[fp.I_S][j] / x1[fp.I_S][j]), want, delta=1e-6)

    def test_training_resumes_growth_after_detraining(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        ug, u0z = dict(u0, g=np.full(3, 1.5), gM=0.0), dict(u0, g=np.zeros(3), gM=0.0)
        x1 = integrate(m, x0, ug, 182.0).y[:, -1]
        x2 = solve_ivp(fp.rhs, (182.0, 266.0), x1, method="RK45", rtol=1e-10, atol=1e-12, args=(u0z, m)).y[:, -1]
        self.assertTrue(np.all(x2[fp.I_T] < x1[fp.I_T]) and np.all(x2[fp.I_S] < x1[fp.I_S]))
        x3 = solve_ivp(fp.rhs, (266.0, 364.0), x2, method="RK45", rtol=1e-10, atol=1e-12, args=(ug, m)).y[:, -1]
        for j in range(3):
            T3 = x2[fp.I_T][j] + 1.5 * 98.0 / 7.0                     # T restarts from its detrained value
            self.assertAlmostEqual(x3[fp.I_T][j], T3, delta=1e-8)
            want = f_E(m, T3) - f_E(m, x2[fp.I_T][j]) - (lam_int(m, j, 364.0) - lam_int(m, j, 266.0))
            self.assertAlmostEqual(math.log(x3[fp.I_S][j] / x2[fp.I_S][j]), want, delta=1e-6)

    def test_detraining_is_per_lift(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        x1 = integrate(m, x0, dict(u0, g=np.full(3, 1.5), gM=0.0), 182.0).y[:, -1]
        x2 = solve_ivp(fp.rhs, (182.0, 224.0), x1, method="RK45", rtol=1e-10, atol=1e-12,
                       args=(dict(u0, g=np.array([1.5, 0.0, 1.5]), gM=0.0), m)).y[:, -1]
        self.assertLess(x2[fp.I_T][1], x1[fp.I_T][1])                   # only the lift without stimulus detrains
        self.assertGreater(x2[fp.I_T][0], x1[fp.I_T][0])
        self.assertGreater(x2[fp.I_T][2], x1[fp.I_T][2])

    def test_no_stimulus_is_lambda_only_and_T_zero_stays(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        sol = integrate(m, x0, dict(u0, g=np.zeros(3), gM=0.0), 364.0)
        np.testing.assert_array_equal(sol.y[fp.I_T, -1], 0.0)
        for j in range(3):
            self.assertAlmostEqual(math.log(sol.y[fp.I_S, -1][j] / x0[fp.I_S][j]), -lam_int(m, j, 364.0), delta=1e-8)

    def test_more_training_never_lowers_strength(self):
        P, info, u0, _ = person()
        m, x0 = P["model"], P["x0"]
        prev = None
        for gv in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            s = integrate(m, x0, dict(u0, g=np.full(3, gv), gM=0.0), 364.0).y[fp.I_S, -1]
            if prev is not None:
                self.assertTrue(np.all(s >= prev - 1e-12))
            prev = s

    def test_no_lambda_gives_pure_growth(self):
        P, info, u0, _ = person()
        mz = dataclasses.replace(P["model"], lam_par=np.zeros(3))
        sol = integrate(mz, P["x0"], dict(u0, g=np.full(3, 1.0), gM=0.0), 182.0)
        for j in range(3):
            self.assertAlmostEqual(math.log(sol.y[fp.I_S, -1][j] / P["x0"][fp.I_S][j]), f_E(mz, 26.0), delta=1e-7)


class EStimulusG1(unittest.TestCase):
    def test_m06_g1(self):
        P, info, u0, sym = person()
        rows = lambda n: [dict(exercise="barbell_back_squat", weight_kg=None, reps=8, rir=2)] * n   # noqa: E731
        ex = m06.RollingExposure()

        class Ev:
            EI_kcal, carb, prot, fat, minutes, nut_rule, q, A, Em = 2000.0, 250.0, 100.0, 60.0, 0, None, None, None, 2000.0

        days = [rows(3), [], [], rows(3), [], [], []]
        for sr in days:
            ev = Ev()
            ev.set_rows = sr
            u, log, week = ex.day_input(ev, P["x0"], P["BW0"], P, sym, P["bp"], info["age"])
        j = fp.LIFTS.index("squat")
        V, F, w = week["V7"][j], 2.0, week["wbar"][j]
        self.assertEqual(V, 6.0)
        self.assertAlmostEqual(u["g"][j], w * F * (V / F) / (V / F + 1.0), places=12)

    def test_switch_off_keeps_old_g(self):
        sym, beh = fe.r6c_reference()
        P, info = c2.setup(0, sym, beh, n=40)
        self.assertIsNone(P["model"].c4)
        self.assertIsNone(sym.c4_law)


class C6NoSmmToStrength(unittest.TestCase):
    def test_strength_rate_does_not_depend_on_smm(self):
        P, info, u0, _ = person()
        m, x = P["model"], P["x0"].copy()
        x[fp.I_T] = np.array([5.0, 10.0, 20.0])
        u = dict(u0, g=np.array([1.0, 0.0, 2.0]), gM=1.0)
        a = fp.rhs(30.0, x, u, m)
        x2 = x.copy()
        x2[fp.I_M] *= 0.8
        b = fp.rhs(30.0, x2, u, m)
        np.testing.assert_array_equal(a[fp.I_S], b[fp.I_S])
        np.testing.assert_array_equal(a[fp.I_T], b[fp.I_T])


if __name__ == "__main__":
    unittest.main()
