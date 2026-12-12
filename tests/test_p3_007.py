"""FG-P3-007 / FG-P4-005 / FG-P5-004: pre-registered checks (docs/validation_p3_007_prereg.md sections 2-3)."""
import json
import math
import os
import sys
import unittest
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import behaviour_v2 as bv  # noqa: E402
import p3_006_paths as px  # noqa: E402
import pilot_engine as pe  # noqa: E402

C7 = json.load(open(os.path.join(ROOT, "calibration", "p3_007_estimates.json")))
B7 = json.load(open(os.path.join(ROOT, "calibration", "p4_005_behaviour.json")))


class Configs(unittest.TestCase):
    def test_p5_003_defaults_unchanged(self):
        p = px.PathConfig()
        self.assertEqual((p.E5, p.E8_a, p.E2_liao, p.E4b_xi, p.E7_rir, p.E8_mref), ("on", 2.0 / 3.0, 0.0, "p3_006", False, "p_ref"))
        self.assertEqual(pe.p5_003_configs()[0]["paths"], px.PathConfig())
        self.assertFalse(px.PathConfig.off().any_on())
        b = bv.BehaviourParamsV2()
        self.assertEqual((b.kernel_mode, b.carry_rho, b.log_dropout_scale_wk, b.habituation_scope, b.psi_A), ("decomposed", 0.0, 0.0, "all", 0.3))

    def test_p5_004_reference_from_calibration(self):
        p = px.PathConfig.p5_004()
        self.assertAlmostEqual(p.E8_a, C7["P2_E8"]["a_hat"], places=12)
        self.assertAlmostEqual(p.E2_liao, -0.12, places=12)
        self.assertEqual((p.E5, p.E4b_xi, p.E7_rir, p.E8_mref, p.E3), ("deadlift_ferreira", "p3_007", True, "p_ref", "off"))
        b = bv.p5_004_behaviour()
        self.assertEqual(dict(b["J_eff_domain"])["sessions"], B7["B1_sessions"]["J_eff"])
        self.assertAlmostEqual(b["psi_A"], 0.58)
        self.assertAlmostEqual(b["carry_rho"], (0.15 / 0.71) ** 0.25, places=3)
        self.assertEqual(b["habituation_scope"], "domain")


class PhysiologyElements(unittest.TestCase):
    def test_e5_deadlift_ferreira(self):
        q = px.q_caf_level(10 * px.C_STAR_3, 80.0, "deadlift_ferreira")
        self.assertAlmostEqual(q[2], math.log(1 + 2.8 * 0.60 / 0.52 / 100), places=12)
        self.assertAlmostEqual(q[1], math.log(1.028), places=12)
        self.assertEqual(px.q_caf_level(10 * px.C_STAR_3, 80.0, "on")[2], 0.0)
        self.assertTrue(np.allclose(px.q_caf(1.3, 1.3, 80.0, "deadlift_ferreira"), 0.0, atol=1e-15))   # centred on habitual

    def test_f_rir(self):
        self.assertEqual(px.f_rir(2, 2.0), 1.0)
        self.assertEqual(px.f_rir(None, 2.0), 1.0)
        self.assertAlmostEqual(px.f_rir(3, 2.0), math.exp(C7["P3_E7"]["Hypertrophy"]["rel_slope_per_RIR"]), places=12)
        self.assertGreater(px.f_rir(0, 2.0), 1.0)       # closer to failure -> larger hypertrophy stimulus

    def test_e2_liao(self):
        self.assertEqual(px.p_exec_liao(0.7, 5.0, 7.0, 0.0), 0.7)
        self.assertAlmostEqual(px.p_exec_liao(0.7, 7.0, 7.0, -0.12), 0.7, places=12)
        self.assertGreater(px.p_exec_liao(0.7, 6.0, 7.0, -0.12), 0.7)     # Liao sign: shorter 2-night mean -> more activity
        self.assertLess(px.p_exec_liao(0.7, 8.0, 7.0, -0.12), 0.7)

    def test_tau_scenario_lookup(self):
        sc = C7["P1_scenario"]
        cfg = pe.PhysioConfig(tau_M=sc["tau_M"])
        self.assertAlmostEqual(pe.k_M_for(cfg), sc["k_M"], places=15)
        self.assertAlmostEqual(pe.alpha_P_for(px.load_calibration(), sc["tau_M"]), sc["alpha_P"], places=15)
        self.assertAlmostEqual(pe.alpha_P_for(px.load_calibration(), 26.0), px.load_calibration()["alpha_P_by_tau"]["26"], places=15)

    def test_e4b_selected_model(self):
        r = C7["P7_E4b"]
        self.assertEqual(r["selected"], "M1 (xi)")
        crit = r["criterion_sse_plus_2k"]
        self.assertEqual(min(crit, key=crit.get), "M1 (xi)")
        self.assertFalse(r["xi_ci_includes_0"])


class BehaviourKernels(unittest.TestCase):
    def test_expected_J_decomposed(self):
        self.assertAlmostEqual(bv.expected_J_decomposed(bv.params_for("mid")), B7["old_J_eff"], places=6)

    def test_effective_mean_matches_target(self):
        bp = bv.params_for("mid", **bv.p5_004_behaviour())
        crn = bv.CRN(1, 0)
        for dom, target in bp.J_eff_domain:
            Js = [bv.decide(dict(item_id=f"i{k}", domain=dom), 0, crn, bp, 0)["J"] for k in range(3000)]
            self.assertAlmostEqual(float(np.mean(Js)), target, delta=0.03, msg=dom)
        # habituation lowers execution; unidentified domains keep the decomposed kernel
        d0 = np.mean([bv.decide(dict(item_id=f"i{k}", domain="sessions"), 0, crn, bp, 0)["executes"] for k in range(3000)])
        d50 = np.mean([bv.decide(dict(item_id=f"i{k}", domain="sessions"), 50, crn, bp, 0)["executes"] for k in range(3000)])
        self.assertLess(d50, d0)
        self.assertIn(bv.decide(dict(item_id="x", domain="sets"), 0, crn, bp, 0)["D"], bv.D_CATS)

    def test_null_effective(self):
        bp = bv.params_for("null", **bv.p5_004_behaviour())
        crn = bv.CRN(1, 0)
        self.assertTrue(all(bv.decide(dict(item_id=f"i{k}", domain="sleep"), 0, crn, bp, 0)["J"] == 0.0 for k in range(200)))

    def test_scaled_effective_order(self):
        base = bv.p5_004_behaviour()
        lo, hi = dict(bv.scaled_effective("low", base)["J_eff_domain"]), dict(bv.scaled_effective("high", base)["J_eff_domain"])
        mid = dict(base["J_eff_domain"])
        for d in mid:
            self.assertLess(lo[d], mid[d])
            self.assertLessEqual(mid[d], hi[d])
            self.assertLessEqual(hi[d], 0.98)


class EngineP5004(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = pe.demo_population(3, 20261207)
        cls.opl = json.load(open(pe.OPL))["fits"]
        cls.lat = json.load(open(pe.LAT))
        cls.zr = pe.residual_ranks(cls.pop, cls.opl)

    def _run(self, world, cfg, bp, days=84, i=0):
        P, info = pe.setup_person(self.pop.iloc[i].to_dict(), i, cfg, bp, 20261207, self.zr[i], self.opl, self.lat)
        return P, info, pe.simulate_world(P, i, world, bp, cfg, 20261207, days=days)

    def test_logging_stop_records_only(self):
        """B5: after the drawn stop nothing is recorded; execution does not depend on logging (with psi_A = 0, so that the
        Analytics-driven self reaction, which does depend on records, is switched off)."""
        po, bo = pe.p5_004_configs()
        cfg = pe.PhysioConfig(tau_M=26.0, **po)
        bp_stop = bv.params_for("mid", **dict(bo, log_dropout_scale_wk=1e-3, psi_A=0.0))         # stops at once
        bp_full = bv.params_for("mid", **dict(bo, log_dropout_scale_wk=0.0, psi_A=0.0))
        _, _, r1 = self._run("A", cfg, bp_stop, days=28)
        _, _, r2 = self._run("A", cfg, bp_full, days=28)
        n1, n2 = sum(r1["n_obs_rows"].values()), sum(r2["n_obs_rows"].values())
        self.assertLess(n1, n2 / 10.0)        # only day 0 (stop at 0.007 days) is recorded
        self.assertGreater(n2, 0)
        # the stand-alone execution of sessions does not depend on logging; loads follow records, so S may differ
        self.assertEqual(r1["events"][("WorkoutSession", "true")], r2["events"][("WorkoutSession", "true")])

    def test_no_reaction_after_app_stop(self):
        """B5: after the logging stop the Insight is not used (no pi_A reaction, no Guidance items)."""
        po, bo = pe.p5_004_configs()
        cfg = pe.PhysioConfig(tau_M=26.0, **po)
        bp = bv.params_for("mid", **dict(bo, log_dropout_scale_wk=1e-3))
        _, _, r = self._run("B", cfg, bp, days=42)
        self.assertTrue(all(x["status"] == "app_stopped" for x in r["insight_log"] if x["week"] >= 1))
        self.assertEqual(r["decisions"], [])

    def test_null_identical_and_energy(self):
        po, bo = pe.p5_004_configs()
        cfg = pe.PhysioConfig(tau_M=26.0, **po)
        bp = bv.params_for("null", **bo)
        _, _, a = self._run("A", cfg, bp)
        _, _, b = self._run("B", cfg, bp)
        self.assertEqual(a["traj_hash"], b["traj_hash"])
        self.assertLessEqual(a["diag"]["max_energy_residual"], 1e-6)

    def test_mref_habitual_differs_only_in_reference(self):
        po, bo = pe.p5_004_configs()
        from dataclasses import replace
        cfgA = pe.PhysioConfig(tau_M=26.0, **po)
        cfgB = pe.PhysioConfig(tau_M=26.0, paths=replace(po["paths"], E8_mref="habitual"))
        bp = bv.params_for("mid", **bo)
        PA, iA = pe.setup_person(self.pop.iloc[0].to_dict(), 0, cfgA, bp, 20261207, self.zr[0], self.opl, self.lat)
        PB, iB = pe.setup_person(self.pop.iloc[0].to_dict(), 0, cfgB, bp, 20261207, self.zr[0], self.opl, self.lat)
        self.assertTrue(np.array_equal(PA["x0"], PB["x0"]))
        self.assertIn("fH_ref", iB)
        # f_H at the habitual protein below P_ref gives a lower reference path
        if iB["P_hab_g_kg"] < px.P_REF:
            self.assertLess(iB["M_ref_52wk"], iA["M_ref_52wk"])

    def test_r1prime_reproduces_p5_003(self):
        path = os.path.join(ROOT, "results", "p5_003", "new-mid_tau26", "diagnostics.csv.gz")
        if not os.path.exists(path):
            self.skipTest("results/p5_003 not present (local only)")
        import pandas as pd
        d = pd.read_csv(path)
        po, bo = pe.p5_003_configs()
        cfg, bp = pe.PhysioConfig(tau_M=26.0, **po), bv.params_for("mid", **bo)
        pop = pe.demo_population(10, 20261207)
        zr = pe.residual_ranks(pop, self.opl)
        P, info = pe.setup_person(pop.iloc[1].to_dict(), 1, cfg, bp, 20261207, zr[1], self.opl, self.lat)
        r = pe.simulate_world(P, 1, "B", bp, cfg, 20261207)
        self.assertEqual(r["traj_hash"], d[(d.pid == info["pid"]) & (d.world == "B")].traj_hash.iloc[0])


if __name__ == "__main__":
    unittest.main()
