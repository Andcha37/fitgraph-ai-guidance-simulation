"""R6-C C4 strength law in M07 (docs/fg_reset_001_r6c_c4_m07_prereg.md, amendment A1)."""
import dataclasses
import json
import math
import os
import sys
import unittest

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import fg_r2_checks as c2  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
from fgm import m01_population as m01  # noqa: E402

SEED = c2.SEED
_CACHE = {}


def person(variant="P", min_age=45):
    """First demo person at or above min_age, set up under R6-C4 main."""
    key = (variant, min_age)
    if key not in _CACHE:
        sym, beh = fe.r6c4_reference(variant=variant)
        for i in range(40):
            P, info = c2.setup(i, sym, beh, n=40)
            if P is not None and info["age"] >= min_age:
                R = fe.simulate_world(P, i, "0", sym, beh, SEED, days=7)
                _CACHE[key] = (P, info, dict(R["u_log"][0]))
                break
    return _CACHE[key]


def integrate(m, x0, u, days):
    sol = solve_ivp(fp.rhs, (0.0, days), x0, method="RK45", rtol=1e-10, atol=1e-12, args=(u, m), dense_output=True)
    assert sol.success
    return sol


def lam_int(m, j, days):
    """int_0^t lambda_j(a) dt in years (lin30 / lin40 / step30)."""
    a0, a1 = m.age0, m.age0 + days / fp.DPY
    if m.lam_kind == "step30":
        return m.lam_par[j] * (max(a1 - 30, 0) - max(a0 - 30, 0))
    K = 30.0 if m.lam_kind == "lin30" else 40.0
    return m.lam_par[j] * (max(a1 - K, 0) ** 2 - max(a0 - K, 0) ** 2) / 2.0


class C4Params(unittest.TestCase):
    def test_beta_tr_and_lambda_from_json_only(self):
        P, info, _ = person()
        d = json.load(open(m01.C4_JSON))["results"]
        sk = "M" if info["sex"] == "M" else "F"
        for j, l in enumerate(fp.LIFTS):
            f = d[f"{sk}_{l}"]["main"]
            self.assertAlmostEqual(P["model"].beta[j], f["coef"]["ltm"] + f["coef"]["ltmZ"] * (info["age"] - 40) / 10, places=12)
            self.assertAlmostEqual(P["model"].lam_par[j], d[f"{sk}_{l}"]["lambda_H"] / 25.0, places=12)
        self.assertTrue(np.all(P["model"].beta > 0))
        self.assertEqual(P["model"].c.tolist(), [P["model"].c[0]] * 3)            # variant P keeps c_S

    def test_switch_off_is_old_model(self):
        sym, beh = fe.r6c_reference()
        P, info = c2.setup(0, sym, beh, n=40)
        self.assertIsNone(P["model"].c4)
        self.assertIsNone(sym.c4_law)
        self.assertNotIn("beta_tr", info)

    def test_scenarios_load(self):
        for sc in fe.C4_SCENARIOS:
            sym, beh = fe.r6c4_reference(sc)
            P, info = c2.setup(0, sym, beh, n=40)
            self.assertIsNotNone(P, sc)
            self.assertEqual(info["c4_scenario"], sc)


class C4ClosedForm(unittest.TestCase):
    def _run(self, variant, g, days):
        P, info, u = person(variant)
        m = P["model"]
        u = dict(u, g=np.array(g, float), gM=0.0)
        return m, P["x0"], u, integrate(m, P["x0"], u, days)

    def test_P_trained_52_weeks(self):
        m, x0, u, sol = self._run("P", [1.0, 0.5, 0.0], 364.0)
        for j, gj in enumerate((1.0, 0.5, 0.0)):
            want = m.beta[j] * math.log1p(gj * 52.0 / m.c[j]) - lam_int(m, j, 364.0)
            got = math.log(sol.y[fp.I_S, -1][j] / x0[fp.I_S][j])
            self.assertAlmostEqual(got, want, delta=1e-6 * max(1.0, abs(want)))

    def test_P_no_stimulus_is_lambda_only(self):
        m, x0, u, sol = self._run("P", [0.0, 0.0, 0.0], 364.0)
        for j in range(3):
            self.assertAlmostEqual(math.log(sol.y[fp.I_S, -1][j] / x0[fp.I_S][j]), -lam_int(m, j, 364.0), delta=1e-8)
        self.assertTrue(np.all(sol.y[fp.I_S, -1] < x0[fp.I_S]))      # age >= 45: decline

    def test_P_detraining_gain_decays_and_lambda_separate(self):
        P, info, u0 = person("P")
        m, x0 = P["model"], P["x0"]
        s1 = integrate(m, x0, dict(u0, g=np.array([1.0, 1.0, 1.0]), gM=0.0), 182.0)
        x1 = s1.y[:, -1]
        s2 = solve_ivp(fp.rhs, (182.0, 364.0), x1, method="RK45", rtol=1e-10, atol=1e-12, args=(dict(u0, g=np.zeros(3), gM=0.0), m))
        for j in range(3):
            T1 = x1[fp.I_T][j]
            u_start = ((T1 + m.c[j]) / m.c[j]) ** m.beta[j] - 1.0
            u_want = u_start * math.exp(-(182.0 / 7.0) / m.tau_S)
            lam = lam_int(m, j, 364.0) - lam_int(m, j, 182.0)
            got = math.log(s2.y[fp.I_S, -1][j] / x1[fp.I_S][j])
            want = math.log((1 + u_want) / (1 + u_start)) - lam
            self.assertAlmostEqual(got, want, delta=1e-6)

    def test_P_reduces_to_old_law_without_lambda(self):
        P, info, u0 = person("P")
        m = P["model"]
        m0 = dataclasses.replace(m, c4=None, age0=None, lam_kind=None, lam_par=None)
        mz = dataclasses.replace(m, lam_par=np.zeros(3))
        u = dict(u0, g=np.array([1.0, 0.7, 0.3]), gM=0.0)
        a, b = integrate(m0, P["x0"], u, 364.0), integrate(mz, P["x0"], u, 364.0)
        np.testing.assert_allclose(a.y[fp.I_S, -1], b.y[fp.I_S, -1], rtol=1e-9)

    def test_P_more_training_never_lowers_strength(self):
        P, info, u0 = person("P")
        m, x0 = P["model"], P["x0"]
        prev = None
        for gv in (0.0, 0.25, 0.5, 1.0, 2.0):
            s = integrate(m, x0, dict(u0, g=np.full(3, gv), gM=0.0), 364.0).y[fp.I_S, -1]
            if prev is not None:
                self.assertTrue(np.all(s >= prev - 1e-12))
            prev = s

    def test_O_trained_52_weeks(self):
        m, x0, u, sol = self._run("O", [1.0, 0.5, 0.0], 364.0)
        for j, gj in enumerate((1.0, 0.5, 0.0)):
            T = gj * 52.0
            want = m.beta[j] * math.log1p(T / m.c[j]) + m.delta0[j] * T / fp.WPY - lam_int(m, j, 364.0)
            got = math.log(sol.y[fp.I_S, -1][j] / x0[fp.I_S][j])
            self.assertAlmostEqual(got, want, delta=1e-6 * max(1.0, abs(want)))

    def test_O_T_star_is_a_recorded_failure(self):
        P, info, u0 = person("O")
        m = dataclasses.replace(P["model"], delta0=np.array([-5.0, -5.0, -5.0]))
        with self.assertRaises(fp.StateError):
            fp.step_day(m, P["x0"], dict(u0, g=np.ones(3), gM=0.0), 0)


if __name__ == "__main__":
    unittest.main()
