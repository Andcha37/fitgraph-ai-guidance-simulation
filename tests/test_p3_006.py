"""FG-P3-006 / FG-P4-004 / FG-P5-003: pre-registered checks (docs/validation_p3_006_prereg.md sections 3a-3c)."""
import json
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import behaviour_v2 as bv  # noqa: E402
import observation_model as om  # noqa: E402
import p3_005_calibration as c5  # noqa: E402
import p3_005_params as pp  # noqa: E402
import p3_006_paths as px  # noqa: E402
import pilot_engine as pe  # noqa: E402
import qualitative_guidance as qg  # noqa: E402
import system_v3 as s3  # noqa: E402
from physiology_hall import KCAL, rates  # noqa: E402


class R2Neutral(unittest.TestCase):
    def test_neutral_elements(self):
        self.assertTrue(np.all(px.q_sleep(4.0, 7.0, 1.29, "off") == 0))
        self.assertTrue(np.all(px.q_caf(5.0, 1.0, 80.0, "off") == 0))
        self.assertTrue(np.allclose(px.q_caf(1.7, 1.7, 80.0, "on"), 0.0, atol=1e-15))
        self.assertEqual(px.f_rec([3.0] * 5, 7.0, 1.29, "off"), 1.0)
        self.assertAlmostEqual(px.f_protein(px.P_REF, 1.1), 1.0, places=15)
        self.assertAlmostEqual(px.w_load(0.70), 1.0, places=15)
        self.assertEqual(px.kappa_ref(30.0, 0.02, None, 20.0), 0.0)
        self.assertEqual(px.p_exec_day(0.8, 3.0, 7.0, 0.0), 0.8)
        self.assertEqual(px.dEI_sleep_kcal(8.0, 7.0, 0.5, "tasali_sym"), 0.0)   # habitual >= 6.5 h: not applied
        self.assertAlmostEqual(px.dEI_sleep_kcal(6.0, 6.0, 0.49, "tasali_sym"), 0.0, places=9)
        self.assertFalse(px.PathConfig.off().any_on())
        self.assertTrue(px.PathConfig().any_on())

    def test_habitual_expectation_of_q_sleep_is_zero(self):
        mu, sd = 6.4, 1.29
        pi = px.pi_short(mu, sd)
        e = pi * px.q_sleep(5.0, mu, sd, "region") + (1 - pi) * px.q_sleep(8.0, mu, sd, "region")
        self.assertTrue(np.allclose(e, 0.0, atol=1e-15))


class C6E1Sleep(unittest.TestCase):
    def test_ratio_and_reps(self):
        mu, sd = 7.0, 1.29
        A5 = 100.0 * np.exp(px.q_sleep(5.0, mu, sd, "region"))
        A8 = 100.0 * np.exp(px.q_sleep(8.0, mu, sd, "region"))
        np.testing.assert_allclose(A5 / A8, [1 - 0.0163, 1 - 0.0342, 1 - 0.0342], rtol=1e-12)
        for l, j in (("squat", 1), ("bench", 0)):
            r5 = om.max_reps(80.0 / A5[j], l, 0.0)
            r8 = om.max_reps(80.0 / A8[j], l, 0.0)
            self.assertLessEqual(r5, r8)

    def test_modes(self):
        q = px.q_sleep(5.0, 7.0, 1.29, "pm")
        self.assertTrue(np.all(q < 0))


class C6E5Caffeine(unittest.TestCase):
    def test_reference_dose_effects(self):
        W, Sb = 80.0, 100.0
        C = px.c_star([(17.0, 6.0 * W)], 18.0, W)
        self.assertGreaterEqual(C, px.C_STAR_3)
        q = px.q_caf(C, 0.0, Sb, "on")
        self.assertAlmostEqual(math.exp(q[1]) - 1, 0.028, places=12)
        self.assertAlmostEqual(Sb * math.exp(q[0]) - Sb, 2.01, places=9)
        self.assertEqual(q[2], 0.0)
        self.assertGreater(px.q_caf(C, 0.0, Sb, "deadlift_transfer")[2], 0.0)

    def test_habitual_and_timing(self):
        W = 70.0
        hab = px.c_star([(8.0, 100.0), (13.0, 100.0)], 18.0, W)
        self.assertTrue(np.allclose(px.q_caf(hab, hab, 90.0, "on"), 0.0))
        earlier = px.c_star([(7.0, 100.0), (9.0, 100.0)], 18.0, W)
        self.assertLess(px.q_caf(earlier, hab, 90.0, "on")[1], 0.0)      # moving caffeine earlier lowers A
        self.assertEqual(px.c_star([(19.0, 200.0)], 18.0, W), 0.0)       # after the session: not used


class C6E2E3(unittest.TestCase):
    def test_e2_shape(self):
        self.assertGreater(px.p_exec_day(0.85, 7.0 - 1.5, 7.0, 0.25), 0.85)
        self.assertLess(px.p_exec_day(0.85, 7.0 - 4.0, 7.0, 0.25), 0.85)
        self.assertEqual(px.p_exec_day(0.85, 7.0, 7.0, 0.25), 0.85)

    def test_e3_saner(self):
        lo = px.f_rec([3.0] * 5, 7.0, 1.29, "saner_upper")
        self.assertAlmostEqual(lo, (1 - (1 - px.SANER_RATIO)) / (1 - (1 - px.SANER_RATIO) * px.e3_expected_D(1.29)), places=12)
        self.assertLess(lo, 1.0)


class C6E4(unittest.TestCase):
    def test_tasali_slope(self):
        sd7 = pp.SLEEP_SD_H / math.sqrt(7)
        self.assertAlmostEqual(px.dEI_sleep_kcal(7.2, 6.0, sd7, "tasali_sym"), -162.3 * 1.2, places=6)
        self.assertAlmostEqual(px.dEI_sleep_kcal(9.0, 6.0, sd7, "tasali_sym"), -162.3 * 1.5, places=6)   # range cap
        self.assertEqual(px.dEI_sleep_kcal(7.2, 6.6, sd7, "tasali_sym"), 0.0)                          # population limit

    def test_partition_energy_conserved(self):
        m, M0 = __import__("p3_006_calibration").ned_model()
        x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
        u = dict(EI=1450 * KCAL, CI=0.48 * 1450 * KCAL, delta=m.base.delta)
        r0 = rates(x[:5], u, m.base, m.hall)
        r1 = rates(x[:5], dict(u, xi_p=1.5), m.base, m.hall)
        self.assertLess(r0["Q"], 0)
        self.assertGreater(r1["p"], r0["p"])
        self.assertLess(abs(r1["energy_residual"]), 1e-6)
        self.assertLess(r1["dx"][1], r0["dx"][1])        # more lean lost
        r2 = rates(x[:5], dict(u, EI=4000 * KCAL, CI=0.5 * 4000 * KCAL, xi_p=1.5), m.base, m.hall)
        r3 = rates(x[:5], dict(u, EI=4000 * KCAL, CI=0.5 * 4000 * KCAL), m.base, m.hall)
        self.assertEqual(r2["p"], r3["p"])                # surplus: no partition shift

    def test_calibration_file(self):
        cal = px.load_calibration()
        self.assertTrue(0.0 < cal["xi_s"] < 3.0)
        for t in ("8", "26", "52"):
            self.assertGreater(cal["alpha_P_by_tau"][t], 0.0)


class C6E6E7(unittest.TestCase):
    def test_protein_breakpoint(self):
        a = 1.0
        self.assertGreater(px.f_protein(1.6, a), px.f_protein(1.4, a))
        self.assertEqual(px.f_protein(2.5, a), px.f_protein(1.62, a))
        self.assertGreater(px.f_protein(0.2, a), 0.0)

    def test_load_weights(self):
        self.assertAlmostEqual(px.w_load(0.875), 1.723 / 1.463, places=12)
        self.assertAlmostEqual(px.w_load(0.30), 1.123 / 1.463, places=12)      # flat below the low centre
        self.assertNotEqual(px.w_load(20.0 / 100.0), px.w_load(80.0 / 100.0))
        V_ref = 6.0
        self.assertAlmostEqual(float(s3.dose_strength(V_ref * px.w_load(0.70), V_ref)), 1.0, places=12)


class C6E8(unittest.TestCase):
    def _run(self, a8, weeks=52):
        tau, kM = 26.0, json.load(open(os.path.join(ROOT, "calibration", "p3_005_kM.json")))["k_M_by_tau"]["26"]
        m, M0, EI_b, delta = c5.reference_model(tau, kM)
        beta, c = np.array([0.06, 0.05, 0.045]), np.array([20.0, 26.0, 30.0])
        x = m.x0(np.array([80.0, 100.0, 120.0]), M0)
        if a8:
            TMg, Mg = s3.reference_M_path(m, x, dict(EI=EI_b, CI=0.55 * EI_b, delta=delta))
            m.strength = s3.StrengthLog(beta=beta, c=c, a=a8, b_N=beta, M_ref_T=TMg, M_ref=Mg)
        else:
            m.strength = s3.StrengthLog(beta=beta, c=c)
        out = {}
        for day in range(weeks * 7):
            u = dict(EI=EI_b, CI=0.55 * EI_b, g=np.ones(3), gM=1.0, delta=delta)
            x, _ = s3.step_day(m, x, u, day)
            if (day + 1) % 91 == 0:
                out[(day + 1) // 7] = x[s3.I_S].copy()
        return out

    def test_reference_trajectory_preserved(self):
        old, new = self._run(0.0), self._run(2 / 3)
        for w in (13, 26, 52):
            np.testing.assert_allclose(new[w] / old[w], 1.0, atol=0.01)

    def test_deficit_lowers_S_only_with_E8(self):
        tau, kM = 26.0, json.load(open(os.path.join(ROOT, "calibration", "p3_005_kM.json")))["k_M_by_tau"]["26"]
        res = {}
        for a8 in (0.0, 2 / 3):
            m, M0, EI_b, delta = c5.reference_model(tau, kM)
            beta, c = np.array([0.05] * 3), np.array([26.0] * 3)
            x = m.x0(np.array([80.0, 100.0, 120.0]), M0)
            if a8:
                TMg, Mg = s3.reference_M_path(m, x, dict(EI=EI_b, CI=0.55 * EI_b, delta=delta))
                m.strength = s3.StrengthLog(beta=beta, c=c, a=a8, b_N=beta, M_ref_T=TMg, M_ref=Mg)
            else:
                m.strength = s3.StrengthLog(beta=beta, c=c)
            for day in range(56):
                x, _ = s3.step_day(m, x, dict(EI=0.75 * EI_b, CI=0.55 * 0.75 * EI_b, g=np.ones(3), gM=1.0, delta=delta), day)
            res[a8] = x[s3.I_S].copy()
        self.assertTrue(np.all(res[2 / 3] < res[0.0]))

    def test_a_requires_bN(self):
        with self.assertRaises(ValueError):
            s3.StrengthLog(beta=[0.05] * 3, c=[26.0] * 3, a=0.5)


class C6Decay(unittest.TestCase):
    def test_cessation_trajectory(self):
        """6 weeks of training, then 6 weeks without the lift: bench loss vs Ogasawara (-2.0 %, -3.3 %)."""
        tau, kM = 26.0, json.load(open(os.path.join(ROOT, "calibration", "p3_005_kM.json")))["k_M_by_tau"]["26"]
        m, M0, EI_b, delta = c5.reference_model(tau, kM)
        x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
        S0 = 0.75 * x[s3.I_S]          # novices as in Ogasawara: a large trained surplus above the pre-training level
        bp = bv.BehaviourParamsV2()
        last = {l: -1 for l in s3.LIFTS}
        win = []
        S_at = {}
        for day in range(84):
            train = day < 42 and day % 7 in (0, 2, 4)
            if train:
                last = {l: day for l in s3.LIFTS}
            win = (win + [2.0 if train else 0.0])[-7:]
            g = np.full(3, float(s3.dose_strength(sum(win), 6.0)))
            u = dict(EI=EI_b, CI=0.55 * EI_b, g=g, gM=0.0, delta=delta, **pe.decay_inputs(day, last, S0, s3.LIFTS, bp, x))
            x, _ = s3.step_day(m, x, u, day)
            S_at[day + 1] = x[s3.I_S][0]
        last_ex = 39
        Sl = S_at[last_ex + 1]                      # after the last session (pre-registered reading)
        loss1 = 1 - S_at[last_ex + 1 + 21] / Sl
        loss2 = 1 - S_at[last_ex + 1 + 42] / S_at[last_ex + 1 + 21]
        self.assertAlmostEqual(loss1, 0.020, delta=0.005)
        self.assertAlmostEqual(loss2, 0.033, delta=0.005)

    def test_soft_floor(self):
        tau, kM = 26.0, 0.0247
        m, M0, EI_b, delta = c5.reference_model(tau, kM)
        S0 = np.array([60.0, 80.0, 100.0])
        x = m.x0(S0 * 1.01, M0)
        for day in range(30):
            u = dict(EI=EI_b, CI=0.55 * EI_b, g=np.zeros(3), gM=0.0, delta=delta, lam=np.full(3, 0.01), S_floor=S0)
            x, _ = s3.step_day(m, x, u, day)
        self.assertTrue(np.all(x[s3.I_S] >= S0 - 1e-3))
        self.assertTrue(np.all(x[s3.I_S] <= S0 * 1.001))


class C6Params(unittest.TestCase):
    def test_gardiner_piecewise(self):
        self.assertAlmostEqual(pp.f_caffeine_min(100, 4.0, "piecewise"), -4.4, places=9)
        for h in (4.0, 8.0, 12.0):
            self.assertAlmostEqual(pp.f_caffeine_min(400, h, "piecewise"), pp.f_caffeine_min(400, h, "linear"), places=12)
        self.assertAlmostEqual(pp.f_caffeine_min(100, 4.0, "linear"), -12.65, places=9)

    def test_met60_discontinuity(self):
        e59 = pp.session_energy_kj_age("02054", 3.5, 70.0, 50.0, 59.0)
        e60 = pp.session_energy_kj_age("02054", 3.5, 70.0, 50.0, 60.0)
        self.assertLess(abs(e60 / e59 - 1), 0.05)
        self.assertEqual(pp.session_energy_kj_age("02054", 3.5, 70.0, 50.0, 62.0, older=False), e59)

    def test_pal_truncation_and_han(self):
        for z in (-10.0, -3.0, 0.0, 2.5, 10.0):
            t = pp.truncated_normal_z(z)
            self.assertLessEqual(abs(t), 3.0 + 1e-12)
        self.assertAlmostEqual(pp.truncated_normal_z(0.0), 0.0, places=12)
        self.assertLess(pp.truncated_normal_z(4.0), pp.truncated_normal_z(5.0))   # strictly monotone: no point mass
        self.assertLess(pp.truncated_normal_z(5.0), 3.0)
        self.assertAlmostEqual(pp.pal_total_v2("F", 45, 0.0), 1.44, places=12)
        self.assertAlmostEqual(pp.pal_total_v2("M", 19, 0.0), 1.54, places=12)
        self.assertAlmostEqual(pp.pal_total_v2("M", 30, 0.0, source="kim2017"), 1.55, places=12)

    def test_decay_lambda_refit(self):
        self.assertAlmostEqual(1 - math.exp(-14 * pp.DECAY_LAMBDA_V2), 0.0213, places=3)
        self.assertAlmostEqual(1 - math.exp(-21 * pp.DECAY_LAMBDA_V2), 0.0317, places=3)


class D4D8(unittest.TestCase):
    def test_gold_labels(self):
        gold = qg.load_gold()
        self.assertEqual(len(gold["items"]), 21)
        self.assertEqual([e for it in gold["items"] for e in qg.validate(it)], [])

    def test_leg_extension_unmapped(self):
        import guidance_parser as gp
        import fitgraph_adapter as fa
        self.assertIsNone(gp.SIM_TO_FG["leg_extension"])
        self.assertNotEqual(gp.SIM_TO_FG.get("leg_extension"), "leg_press")
        self.assertIn("leg_extension", bv.ALL_EXERCISES)


class EngineFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = pe.demo_population(3, 20261207)
        cls.opl = json.load(open(pe.OPL))["fits"]
        cls.lat = json.load(open(pe.LAT))
        cls.zr = pe.residual_ranks(cls.pop, cls.opl)

    def _person(self, i, cfg, bp):
        P, info = pe.setup_person(self.pop.iloc[i].to_dict(), i, cfg, bp, 20261207, self.zr[i], self.opl, self.lat)
        return P, info

    def test_final_week_from_days(self):
        cfg, bp = pe.PhysioConfig(tau_M=26.0), bv.params_for("mid")
        P, info = self._person(0, cfg, bp)
        r = pe.simulate_world(P, 0, "A", bp, cfg, 20261207, days=28)
        self.assertEqual(r["final_week"], 4)
        self.assertEqual({t["week"] for t in r["tests"]}, {0, 4})

    def test_r1_prior_reproduces_p5_002(self):
        path = os.path.join(ROOT, "results", "p5_002", "beh-mid_tau26", "diagnostics.csv.gz")
        if not os.path.exists(path):
            self.skipTest("results/p5_002 not present (local only)")
        import pandas as pd
        d = pd.read_csv(path)
        po, bo = pe.prior_configs()
        cfg, bp = pe.PhysioConfig(tau_M=26.0, **po), bv.params_for("mid", **bo)
        pop = pe.demo_population(10, 20261207)
        zr = pe.residual_ranks(pop, self.opl)
        P, info = pe.setup_person(pop.iloc[0].to_dict(), 0, cfg, bp, 20261207, zr[0], self.opl, self.lat)
        r = pe.simulate_world(P, 0, "A", bp, cfg, 20261207)
        self.assertEqual(r["traj_hash"], d[(d.pid == info["pid"]) & (d.world == "A")].traj_hash.iloc[0])

    def test_e9_chain(self):
        """late caffeine -> shorter sleep (Gardiner) -> E1 q_sleep and E4 intake for a habitual short sleeper."""
        mu, sd = 6.2, 1.29
        h = mu + pp.f_caffeine_min(300, 3.0, "piecewise") / 60.0 - 0.3
        self.assertLess(h, 6.0)
        self.assertTrue(np.all(px.q_sleep(h, mu, sd, "region") < 0))
        sd7 = sd / math.sqrt(7)
        self.assertGreater(px.dEI_sleep_kcal((6 * mu + h) / 7, mu, sd7, "tasali_sym"), 0.0)


if __name__ == "__main__":
    unittest.main()
