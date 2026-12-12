"""FG-RESET-001(-R1): pre-registered code checks of the minimal reference path (docs/fg_reset_001_prereg.md section 3,
docs/fg_reset_001_r1_prereg.md section 3).
All runs use the labelled technical fixture of fg_reset_checks; nothing here is a research result."""
import json
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
import behaviour_v2 as bv  # noqa: E402


class Gate(unittest.TestCase):
    def test_reference_path_refuses_symbols(self):
        g = fc.gate_check()
        self.assertTrue(g["refused"])
        for k in ("V_ref", "V_B", "RIR_B", "P_B", "alpha_P", "psi_A", "p_accept", "J_accept", "pi0:rir_target"):
            self.assertIn(k, g["missing"])
        for k in ("q_caf_deadlift", "pi0:intake_ar_rho", "pi0:bedtime_uniform_23_24.5", "pi0:meal_n_3_or_4"):
            self.assertNotIn(k, g["missing"])

    def test_smm_shape_result_is_unidentified(self):
        r = json.load(open(os.path.join(ROOT, "calibration", "fg_reset_smm_shape.json")))
        self.assertIsNone(r["selected"])
        self.assertEqual(r["status"], "UNIDENTIFIED")
        self.assertIsNone(fe.symbols_from_calibration().smm_shape)
        for s in ("exp", "loglin"):
            self.assertGreater(abs(r["results"][s]["holdout_78"]["rel_err"]), 0.25)

    def test_unlabelled_values_refused_and_fixture_labelled(self):
        sym, beh = fc.fixtures()
        self.assertEqual(fe.run_gate(sym, beh)["fixture_label"], fc.FIXTURE)
        self.assertFalse(fe.run_gate(sym, beh)["results_reportable"])
        sym.fixture_label = None
        beh.fixture_label = None
        with self.assertRaises(fp.Unidentified):
            fe.run_gate(sym, fe.BehaviourR())

    def test_dose_symbols_raise(self):
        with self.assertRaises(fp.Unidentified):
            fp.dose_strength(np.ones(3), None)
        with self.assertRaises(fp.Unidentified):
            fp.dose_smm(1.0, None)
        with self.assertRaises(fp.Unidentified):
            fp.f_rir(2.0, None)
        with self.assertRaises(fp.Unidentified):
            fp.f_protein(1.6, None, 1.4)
        self.assertTrue(np.all(fp.q_caf(1.0, 1.0, 80.0) == 0.0))
        self.assertAlmostEqual(fp.q_caf(fp.px.C_STAR_3, 0.0, 80.0)[2], math.log(1.0 + 2.8 * fp.px.DL_SQ_ES_RATIO / 100.0), places=12)  # R2: Ferreira transfer


class Physiology(unittest.TestCase):
    def test_m4_hall_reduction(self):
        self.assertTrue(fc.m4_hall_reduction(30)["pass_"])

    def test_m5_strength_exact(self):
        self.assertTrue(fc.m5_strength_exact(60)["pass_"])

    def test_m6_energy_closure(self):
        r = fc.m6_energy_closure(28)
        self.assertTrue(r["pass_"])
        self.assertGreater(r["dM_kg"], 0.0)

    def test_r1_functions(self):
        self.assertEqual(fp.w_load(0.59), fp.W_LOAD_LOW)
        self.assertEqual(fp.w_load(0.60), 1.0)
        self.assertEqual(fp.w_load(0.80), fp.W_LOAD_HIGH)
        self.assertAlmostEqual(fp.f_rir(2.0, 2.0), 1.0)
        self.assertLess(fp.f_rir(4.0, 2.0), 1.0)                     # further from failure -> less accretion (Robinson)
        self.assertAlmostEqual(fp.f_protein(3.0, 0.5, 1.4), fp.f_protein(fp.P_STAR, 0.5, 1.4))   # plateau at P*
        self.assertGreater(fp.f_protein(1.6, 0.5, 1.4), 1.0)

    def test_protein_factor_scales_only_H(self):
        P, _ = fc.person(0)
        m, x = P["model"], P["x0"]
        u = dict(EI=m.base.EI_b, CI=m.base.CI_b, g=np.zeros(3), gM=1.0, delta=m.base.delta)
        d1, r1 = fp.rhs(0.0, x, u, m, full=True)
        d2, r2 = fp.rhs(0.0, x, dict(u, fP=1.3), m, full=True)
        self.assertAlmostEqual(r2["H"], 1.3 * r1["H"], places=12)
        self.assertAlmostEqual(r1["energy_residual"], 0.0, places=6)
        self.assertAlmostEqual(r2["energy_residual"], 0.0, places=6)

    def test_no_extension_terms(self):
        """The minimal RHS has no SMM -> strength, sleep, partition or decay input: extra keys change nothing."""
        P, _ = fc.person(0)
        m, x = P["model"], P["x0"]
        u = dict(EI=m.base.EI_b, CI=m.base.CI_b, g=np.ones(3), gM=1.0, delta=m.base.delta)
        extra = dict(u, fH=2.0, xi_p=1.0, lam=np.ones(3), S_floor=np.ones(3), d=np.ones(3))
        self.assertTrue(np.array_equal(fp.rhs(0.0, x, u, m), fp.rhs(0.0, x, extra, m)))

    def test_observation_layer_does_not_touch_state(self):
        """q_sleep / q_caf change performed reps only: with no session, the state ignores sleep and caffeine."""
        P, _ = fc.person(0)
        m, x = P["model"], P["x0"]
        u = dict(EI=m.base.EI_b, CI=m.base.CI_b, g=np.zeros(3), gM=0.0, delta=m.base.delta)
        self.assertTrue(np.array_equal(fp.step_day(m, x, u, 0)[0], fp.step_day(m, x, dict(u, sleep_h=4.0, caffeine=400), 0)[0]))


class Behaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = fc.b_checks(42)

    def test_m123(self):
        for w in ("M123_A", "M123_B"):
            self.assertTrue(self.res[w]["M1_pass"] and self.res[w]["M2_pass"] and self.res[w]["M3_pass"], w)

    def test_b1_exact_reduction(self):
        self.assertTrue(self.res["B1"]["pass_"])

    def test_b2_null(self):
        self.assertTrue(self.res["B2"]["pass_"])
        self.assertTrue(self.res["B2"]["A_vs_B_mid_differ"])

    def test_b3_b4_time_order_crn(self):
        self.assertTrue(self.res["B3"]["pass_"])
        self.assertTrue(self.res["B4"]["pass_"])

    def test_b6_b7_records_and_gap(self):
        self.assertTrue(self.res["B6"]["pass_"])
        self.assertEqual(self.res["B6"]["opposite_direction"], 0)
        self.assertTrue(set(self.res["B6"]["categories_B"]) <= {"reached", "partial", "none"})
        self.assertTrue(self.res["B7"]["pass_"])

    def test_b9_b10_integrity_and_labels(self):
        self.assertTrue(self.res["B9"]["pass_"])
        self.assertEqual(self.res["B9"]["forced_failure"]["failure_day"], 3)
        self.assertTrue(self.res["B10"]["pass_"])

    def test_no_executes_field(self):
        sym, beh = fc.fixtures()
        d = fe.decide(dict(item_id="x"), 0, fe.bv.CRN(1, 0), beh)
        self.assertNotIn("executes", d)
        self.assertEqual(d["plan_changed"], d["J"] > 0)


class Intake(unittest.TestCase):
    def test_n_checks(self):
        r = fc.n_checks()
        for k in ("N1", "N2", "N3"):
            self.assertTrue(r[k]["pass_"], k)

    def test_no_pal_fallback(self):
        pop, opl, nut = fc.population(3)
        sym, _ = fc.fixtures()
        P, info = fe.setup_person(pop.iloc[0].to_dict(), 0, fc.SEED, sym, opl, None)
        self.assertIsNone(P)
        self.assertEqual(info["failure"], "nutrition_params_missing")


class PrimaryOutcome(unittest.TestCase):
    def test_e1rm_missing_status(self):
        st = fe.bv.ObservedStore()
        t0 = fe.bv.T0
        st.add("WorkoutSet", dict(performed_at=t0 + fe.timedelta(hours=18), exercise="barbell_bench_press", set_index=1, weight_kg=60.0,
                                  reps=12, set_type="working", rir=2, rest_seconds=120))
        st.add("WorkoutSet", dict(performed_at=t0 + fe.timedelta(hours=19), exercise="barbell_back_squat", set_index=1, weight_kg=80.0,
                                  reps=5, set_type="working", rir=2, rest_seconds=120))
        r = fe.record_e1rm(st, t0, t0 + fe.timedelta(days=7))
        self.assertEqual(r["bench"]["status"], "not_evaluable")
        self.assertIsNone(r["bench"]["value"])
        self.assertEqual(r["squat"]["status"], "ok")
        self.assertAlmostEqual(r["squat"]["value"], 80.0 * (1 + 5 / 30))
        self.assertEqual(r["deadlift"]["status"], "not_performed")
        self.assertIsNone(r["deadlift"]["value"])

    def test_decide_categories_and_J(self):
        sym, beh = fc.fixtures()
        crn = fe.bv.CRN(1, 0)
        ds = [fe.decide(dict(item_id=f"i{k}"), 0, crn, beh) for k in range(4000)]
        share = {c: np.mean([d["D"] == c for d in ds]) for c in fe.D_CATS}
        self.assertAlmostEqual(share["accept"], 0.4, delta=0.03)
        self.assertAlmostEqual(share["modify"], 0.2, delta=0.03)
        self.assertTrue(all(d["J"] == 0.0 for d in ds if d["D"] == "reject"))



class R2(unittest.TestCase):
    """FG-RESET-001-R2 (docs/fg_reset_001_r2_prereg.md)."""

    def test_reparameterisation_equivalence(self):
        import fg_r2_checks as rc
        r = rc.e1_equivalence(days=60)
        self.assertLess(r["max_rel"], 1e-8)

    def test_kernel_preserves_expected_J(self):
        for dec in ("oba", "all_accept", "all_or_none"):
            _, beh = fe.r2_reference(decomposition=dec)
            for d, J_eff in beh.J_eff_domain.items():
                p, J = beh.kernel(d)
                if J_eff is None:
                    self.assertIsNone(p)
                    continue
                self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
                self.assertAlmostEqual(float(p[:2].sum() * J), J_eff, places=12)
                self.assertTrue(0.0 <= J <= 1.0)

    def test_gate_r2(self):
        sym, beh = fe.r2_reference()
        g = fe.run_gate(sym, beh)
        self.assertTrue(g["results_reportable"])
        self.assertEqual(g["withheld"], ["J_eff:energy"])
        self.assertEqual(g["model_label"], fe.R2_LABEL)
        sym.status = dict(sym.status, kappa="none")
        with self.assertRaises(fp.Unidentified):
            fe.run_gate(sym, beh)
        s2, b2 = fe.r2_reference(J_eff_domain=dict(beh.J_eff_domain, energy=0.5))
        self.assertEqual(b2.status["J_eff:energy"], "scenario")
        self.assertEqual(fe.run_gate(s2, b2)["withheld"], [])

    def test_withheld_domain_never_changes_plan(self):
        _, beh = fe.r2_reference()
        crn = fe.bv.CRN(1, 0)
        ds = [fe.decide(dict(item_id=f"e{k}", domain="energy"), 0, crn, beh) for k in range(200)]
        self.assertTrue(all(d["D"] == "withheld" and d["J"] == 0.0 and not d["plan_changed"] for d in ds))

    def test_dose_r2_forms(self):
        self.assertAlmostEqual(fp.dose_smm_r2(3.0, 2.0), math.exp(fp.B_RIR_HYP * 2.0) * (2.0 - 1.0), places=12)
        self.assertEqual(float(fp.dose_strength_r2(0.0)), 0.0)
        self.assertAlmostEqual(float(fp.dose_strength_r2(3.0)), 0.75, places=12)

    def test_estimates_file_statuses(self):
        est = json.load(open(os.path.join(ROOT, "calibration", "fg_r2_estimates.json")))
        ref = est["reference"]
        for k in ("c_S", "c_M", "kappa", "alpha_P", "P_cal"):
            self.assertIn(ref[k]["status"], ("fitted", "calibrated", "transfer"))
        self.assertTrue(all(ref["checks"].values()))


class R3(unittest.TestCase):
    """FG-RESET-001-R3 (docs/fg_reset_001_r3_prereg.md)."""

    def test_gate_r3_no_withheld(self):
        sym, beh = fe.r3_reference()
        g = fe.run_gate(sym, beh)
        self.assertTrue(g["results_reportable"])
        self.assertEqual(g["withheld"], [])
        self.assertEqual(g["model_label"], fe.R3_LABEL)
        self.assertTrue(0 <= beh.psi_A <= 1 and all(0 <= v <= 1 for v in beh.J_eff_domain.values()))
        s2, b2 = fe.r3_reference(J_eff_domain=dict(caffeine=None))
        self.assertEqual(fe.run_gate(s2, b2)["withheld"], ["J_eff:caffeine"])

    def test_kernel_later_reject_keeps_EJ(self):
        _, beh = fe.r3_reference(decomposition="oba_later_reject")
        for d, J in beh.J_eff_domain.items():
            p, Jn = beh.kernel(d)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
            self.assertAlmostEqual(float((p[0] + p[1]) * Jn), J, places=12)
            self.assertTrue(0.0 <= Jn <= 1.0 and np.all(p >= 0))

    def test_pi_A_rule_any_reacts_without_deficit(self):
        tr = fe.bv.PersonTraits(pid="t", sex="M", age=30, height_cm=175, n0=3, lifts_done=(), sets_per_ex=3, accessories=("leg_press",),
                                sleep_mean_h=7, bedtime_h=23.5, caffeine_mg=0, caffeine_times_h=(), carb_share=.5, protein_share=.2,
                                fat_share=.3, z_reps={}, p_exec=.8, meal_n=3)
        base = fe.bv.WeekPlan(train_days=[0, 2, 4], sets={"leg_press": 3})
        I = dict(status="valid", sessions_4wk_mean=3.0, sleep_mean_h=7.5)
        crn = fe.bv.CRN(1, 0)
        r2 = fe.bv.self_plan(base, I, tr, 1, crn, fe.bv.BehaviourParamsV2(psi_A=1.0, pi_A_rule="deficit"))
        r3 = fe.bv.self_plan(base, I, tr, 1, crn, fe.bv.BehaviourParamsV2(psi_A=1.0, pi_A_rule="any"))
        self.assertEqual(len(r2.train_days), 3)
        self.assertEqual(len(r3.train_days), 4)

    def test_protein_additive_energy_and_gap(self):
        import fg_r3_checks as c3
        tr = c3.trace()
        add, iso = tr["protein:additive"], tr["protein:isocaloric"]
        d = add["record_B_minus_A"]
        self.assertGreater(d["P"], 0)
        self.assertAlmostEqual(d["C"], 0.0, delta=0.5)                 # rounding of recorded grams only
        self.assertAlmostEqual(d["F"], 0.0, delta=0.5)
        self.assertGreater(add["physiology_EI_kJ_B_minus_A"], 0)
        self.assertAlmostEqual(iso["record_B_minus_A"]["macro_kcal"], 0.0, delta=2.0)
        self.assertAlmostEqual(add["gap_ratio_A"], add["gap_ratio_B"], delta=1e-3)
        self.assertGreater(add["fP_B_minus_A"], 0)
        e = tr["energy:additive"]
        self.assertLess(e["record_B_minus_A"]["kcal"], 0)
        self.assertLess(e["physiology_EI_kJ_B_minus_A"], 0)
        self.assertLess(e["energy_residual"], 1e-6)

    def test_gavanda_inverse_and_alpha_reproduction(self):
        import fg_r3_estimate as r3
        m = r3.m_from_share(0.6, fe.pp.P_EXEC_KAPPA)
        k = fe.pp.P_EXEC_KAPPA
        self.assertAlmostEqual(float(r3.betabinom.sf(25, 30, m * k, (1 - m) * k)), 0.6, places=8)
        est = json.load(open(fe.R3_EST))
        a = est["alpha_P"]["reference"]["alpha"]
        e2 = json.load(open(fe.R2_EST))
        ref = e2["reference"]
        arms = r3.morton_arms(a, ref["kappa"]["value"], ref["c_M"]["value"], e2["smm_level"]["g_B"], ref["smm_shape"]["value"], energy="isocaloric")
        self.assertAlmostEqual(arms["d"], 0.30, places=5)
        self.assertLess(max(arms["ctrl"]["max_energy_residual"], arms["supp"]["max_energy_residual"]), 1e-6)


class R4(unittest.TestCase):
    """FG-RESET-001-R4 (docs/fg_reset_001_r4_prereg.md)."""
    DAYS = 21

    @classmethod
    def setUpClass(cls):
        import fg_r3_checks as c3
        cls.c3 = c3
        sym, beh = fe.r4_reference()
        cls.idx, cls.P = c3.first_ok(sym, beh)

    def _run(self, items, **over):
        kw = dict(decomposition="all_accept", decomposition_domain={}, J_eff_domain=dict(energy=1.0, protein=1.0))
        kw.update(over)
        sym, beh = fe.r4_reference(**kw)
        g = lambda I, store, now, week, ps: [dict(it, item_id=f"w{week}-{k}") for k, it in enumerate(items)]
        A = fe.simulate_world(self.P, self.idx, "A", sym, beh, fc.SEED, days=self.DAYS, guidance_fn=g, keep_events=True)
        B = fe.simulate_world(self.P, self.idx, "B", sym, beh, fc.SEED, days=self.DAYS, guidance_fn=g, keep_events=True)
        return A, B

    @staticmethod
    def _prot(**c):
        return dict(domain="energy", target_var="protein_g_per_kg", direction="increase", magnitude=2.0, unit="g/kg", valid_days=7,
                    constraints=c, appropriate=True, source="test")

    @staticmethod
    def _energy(rel):
        return dict(domain="energy", target_var="energy_rel", direction="decrease" if rel < 0 else "increase", magnitude=abs(rel),
                    unit="relative", valid_days=7, constraints={}, appropriate=True, source="test")

    def _days(self, A, B):
        return [(a, b) for a, b in zip(A["u_log"], B["u_log"]) if b["nut_rule"] is not None]

    def test_isocaloric_item(self):
        A, B = self._run([self._prot(energy_neutral=True)])
        d = self._days(A, B)
        self.assertTrue(d)
        for a, b in d:
            self.assertEqual(b["nut_rule"], "isocaloric")
            self.assertAlmostEqual(b["E_macro_kcal"], a["E_macro_kcal"], places=6)
            self.assertGreaterEqual(b["P_g"], a["P_g"] - 1e-9)
            self.assertAlmostEqual(b["C_g"] * 4 / (b["F_g"] * 9), a["C_g"] * 4 / (a["F_g"] * 9), places=6)   # C:F energy ratio kept

    def test_additive_item(self):
        A, B = self._run([self._prot(energy="additive")])
        for a, b in self._days(A, B):
            self.assertEqual(b["nut_rule"], "additive")
            self.assertAlmostEqual(b["C_g"], a["C_g"], places=6)
            self.assertAlmostEqual(b["F_g"], a["F_g"], places=6)
            self.assertAlmostEqual(b["E_macro_kcal"] - a["E_macro_kcal"], 4 * (b["P_g"] - a["P_g"]), places=6)

    def test_energy_and_protein_together(self):
        A, B = self._run([self._energy(-0.10), self._prot()])
        for a, b in self._days(A, B):
            self.assertEqual(b["nut_rule"], "within_energy_target")
            self.assertAlmostEqual(b["E_macro_kcal"], 0.9 * a["E_macro_kcal"], places=6)
            self.assertGreaterEqual(b["P_g"], a["P_g"] * 0.9 - 1e-9)

    def test_no_condition_takes_default_policy(self):
        A, B = self._run([self._prot()])
        self.assertTrue(all(b["nut_rule"] == "default:additive" for _, b in self._days(A, B)))
        A, B = self._run([self._prot()], protein_energy="isocaloric")
        for a, b in self._days(A, B):
            self.assertEqual(b["nut_rule"], "default:isocaloric")
            self.assertAlmostEqual(b["E_macro_kcal"], a["E_macro_kcal"], places=6)

    def test_reject_equals_A(self):
        A, B = self._run([self._prot(energy_neutral=True), self._energy(-0.1)], J_eff_domain=dict(energy=0.0, protein=0.0))
        self.assertEqual(A["traj_hash"], B["traj_hash"])
        self.assertEqual([e for e in A["event_rows"]], [e for e in B["event_rows"]])

    def test_records_equal_ode_input_and_gap(self):
        A, B = self._run([self._energy(-0.10), self._prot(energy_neutral=True)])
        for r in (A, B):
            self.assertLessEqual(r["diag"]["gap_err_max_kcal"], 0.05 + 4 * 0.05 * 2 + 9 * 0.05 + 1e-9)   # rounding bound of recorded values
            meals = [e for e in r["event_rows"] if e["table"] == "Meal"]
            for day, u in enumerate(r["u_log"]):
                ms = [m for m in meals if m["eaten_at"][:10] == (fe.bv.T0 + fe.timedelta(days=day)).date().isoformat()]
                self.assertAlmostEqual(sum(m["energy_kcal"] for m in ms), u["EI"] / fe.KCAL, delta=0.5)
                self.assertAlmostEqual(sum(m["carbs_g"] for m in ms) * 4, u["CI"] / fe.KCAL, delta=2.0)
                self.assertTrue(all(m[k] >= 0 for m in ms for k in ("energy_kcal", "carbs_g", "protein_g", "fat_g")))

    def test_increase_item_never_lowers_protein(self):
        it = self._prot(energy_neutral=True)
        it["magnitude"] = 0.3                                             # target below habitual intake
        A, B = self._run([it])
        for a, b in self._days(A, B):
            self.assertAlmostEqual(b["P_g"], a["P_g"], places=9)

    def test_analytics_direction_from_content(self):
        tr = fe.bv.PersonTraits(pid="t", sex="M", age=30, height_cm=175, n0=3, lifts_done=(), sets_per_ex=3, accessories=("leg_press",),
                                sleep_mean_h=6.0, bedtime_h=23.5, caffeine_mg=0, caffeine_times_h=(), carb_share=.5, protein_share=.2,
                                fat_share=.3, z_reps={}, p_exec=.75, meal_n=3, n_plan_mean=4.0)
        base = fe.bv.WeekPlan(train_days=[0, 2, 4, 6], sets={"leg_press": 3})
        p = fe.bv.BehaviourParamsV2(psi_A=1.0, pi_A_rule="discrepancy", psi_A_sleep=0.0)
        crn = fe.bv.CRN(1, 0)
        n = lambda s: len(fe.bv.self_plan(base, dict(status="valid", sessions_4wk_mean=s, sleep_mean_h=5.5), tr, 1, crn, p).train_days)
        self.assertEqual(n(3.0), 5)              # below own plan -> increase
        self.assertEqual(n(4.5), 3)              # above own plan -> decrease
        self.assertEqual(n(4.0), 4)              # equal -> unchanged
        self.assertEqual(fe.bv.self_plan(base, dict(status="valid", sessions_4wk_mean=4.0, sleep_mean_h=5.5), tr, 1, crn, p).sleep_shift_min, 0.0)
        self.assertEqual(fe.bv.self_plan(base, dict(status="missing"), tr, 1, crn, p).train_days, base.train_days)

    def test_protein_calibration_reproduces_promiss(self):
        import fg_r4_estimate as r4
        est = json.load(open(fe.R4_EST))["J_protein"]
        ref = est["reference"]
        m = r4.model(ref["J_eff"], ref["T"], ref["decomposition"])
        self.assertAlmostEqual(m["dP"], 0.40, places=4)
        self.assertAlmostEqual(m["reach"], 0.58, places=3)
        self.assertLess(est["J_P"], 1.0)
        _, beh = fe.r4_reference()
        p, J = beh.kernel("protein")
        self.assertAlmostEqual(float(p[0] * J + p[1] * J), est["J_P"], places=12)

    def test_parser_unit_meanings(self):
        import guidance_parser as gp
        ps = fe.bv.WeekPlan(train_days=[0, 2, 4], sets={"barbell_back_squat": 3}, reps_target={"barbell_back_squat": 8})
        ref = dict(as_of="x", last_set={}, protein_g_day=80.0, weight_kg=80.0, protein_g_per_kg=1.0, sleep_h=6.5, caffeine_mg_day=200.0,
                   kcal_day=2400.0, latest_caffeine_h=15.0)
        P = lambda t: gp._parse_text(t, "lifestyle", "g", 1, ps, ref, None)
        o, _ = P("총열량은 유지하면서 단백질을 1.6 g/kg로 늘리세요")
        self.assertEqual((o[0]["value"], o[0]["constraints"]["energy"]), (1.6, "isocaloric"))
        self.assertAlmostEqual(P("단백질을 하루 20g 더 섭취하세요")[0][0]["value"], 100 / 80)
        self.assertAlmostEqual(P("단백질 하루 120g을 목표로 하세요")[0][0]["value"], 120 / 80)
        o, _ = P("총 섭취 열량을 10% 정도 줄이세요")
        self.assertEqual((o[0]["target_var"], o[0]["value"]), ("energy_rel", -0.10))
        for t in ("중량을 5kg 증가하세요", "중량을 5% 증가하세요", "목표 중량 100kg", "반복수를 2회 늘리세요", "목표 반복수 10회"):
            o, f = P(t)
            self.assertEqual(o, [])
            self.assertTrue(f[0].startswith("unmapped"))
        it = [dict(item_id="a", guidance_type="lifestyle", title="단백질", summary="단백질 1.6 g/kg"),
              dict(item_id="b", guidance_type="lifestyle", title="단백질", summary="단백질 2.0 g/kg")]
        out, log = gp.parse_items(it, ps, ref, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual(sorted(l["reason"] for l in log), ["conflict", "mapped"])


class S2(unittest.TestCase):
    """FG-RESET-001 pre-main step 2 (docs/fg_reset_001_s2_prereg.md)."""

    def test_reference_values_and_scenario_labels(self):
        with open(fe.S2_EST) as f:
            r = json.load(f)
        sym, beh = fe.s2_reference()
        self.assertAlmostEqual(sym.tau_S, r["detraining"]["tau_S"]["reference"])
        self.assertAlmostEqual(sym.tau_M, r["detraining"]["tau_M"]["reference"])
        s1, _ = fe.s1_reference()
        self.assertEqual((sym.c_S, sym.smm_shape_par, sym.k_M, sym.beta_scale), (s1.c_S, s1.smm_shape_par, s1.k_M, 1.0))
        self.assertTrue(fe.run_gate(sym, beh)["results_reportable"])
        self.assertEqual(fe.s2_reference(tau_S=None)[0].status["tau_S"], "scenario")
        self.assertEqual(fe.s2_reference(beta_scale=2.0)[0].status["beta_scale"], "scenario")

    def _model(self, tau_S, tau_M):
        import dataclasses
        import fg_reset_smm_shape as fs
        m, M0, EI_b, delta = fs.reference("loglin", 1.0, 0.05)
        return dataclasses.replace(m, beta=np.array([0.07] * 3), c=np.array([1.1] * 3), tau_S=tau_S, tau_M=tau_M,
                                   M_ref=M0 if tau_M else None), M0, EI_b, delta

    def test_decay_terms_in_rhs(self):
        m, M0, EI_b, delta = self._model(30.0, 20.0)
        x = m.x0(np.array([60.0, 80.0, 100.0]), M0)
        x[fp.I_T] = [10.0, 0.0, 5.0]
        x[fp.I_TM] = 8.0
        x[fp.I_M] = M0 + 1.0
        u = dict(EI=EI_b, CI=0.5 * EI_b, g=np.array([0.0, 0.0, 1.0]), gM=0.0, delta=delta)
        dx = fp.rhs(0.0, x, u, m)
        T = x[fp.I_T]
        rel = ((T + m.c) / m.c) ** m.beta - 1.0
        du = m.beta * (1.0 + rel) * dx[fp.I_T] / (T + m.c)                   # d(relative gain)/dt from the state derivative
        self.assertAlmostEqual(du[0], -rel[0] / (fp.DPW * 30.0), places=14)  # g = 0, T > 0: exp(-t / tau_S)
        self.assertEqual(dx[fp.I_T][1], 0.0)                                 # g = 0, T = 0: nothing to lose
        self.assertAlmostEqual(dx[fp.I_T][2], 1.0 / fp.DPW, places=14)       # dosed lift: unchanged growth law
        self.assertAlmostEqual(dx[fp.I_TM], -(8.0 + 1.0) * math.log1p(8.0) / (fp.DPW * 20.0), places=14)
        _, r = fp.rhs(0.0, x, u, m, full=True)
        self.assertAlmostEqual(r["H"], -1.0 / (fp.DPW * 20.0), places=14)
        m0, *_ = self._model(None, None)
        dx0 = fp.rhs(0.0, x, u, m0)
        self.assertEqual(dx0[fp.I_T][0], 0.0)                                 # tau = None: S1 equations
        self.assertEqual(dx0[fp.I_TM], 0.0)
        import dataclasses
        mneg = dataclasses.replace(m, beta=np.array([-0.02, 0.0, 0.07]))
        dxn = fp.rhs(0.0, x, u, mneg)
        self.assertEqual(dxn[fp.I_T][0], 0.0)                                 # beta <= 0: no gain, no decay (S1 law)
        self.assertEqual(dxn[fp.I_T][1], 0.0)

    def test_model_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            self._model(-1.0, None)
        import dataclasses
        m, M0, *_ = self._model(None, None)
        with self.assertRaises(ValueError):
            dataclasses.replace(m, tau_M=10.0)                                # tau_M without M_ref

    def test_tau_none_equals_S1_and_B_without_items_equals_A(self):
        import fg_r3_checks as c3
        s1, b1 = fe.s1_reference()
        sn, bn = fe.s2_reference(tau_S=None, tau_M=None)
        i, P1 = c3.first_ok(s1, b1)
        _, Pn = c3.first_ok(sn, bn)
        for w in ("0", "A"):
            self.assertEqual(fe.simulate_world(P1, i, w, s1, b1, fc.SEED, days=70)["traj_hash"],
                             fe.simulate_world(Pn, i, w, sn, bn, fc.SEED, days=70)["traj_hash"])
        s2, b2 = fe.s2_reference()
        _, P2 = c3.first_ok(s2, b2)
        A = fe.simulate_world(P2, i, "A", s2, b2, fc.SEED, days=70)
        B = fe.simulate_world(P2, i, "B", s2, b2, fc.SEED, days=70, guidance_fn=lambda *a: [])
        self.assertTrue(np.array_equal(A["traj"], B["traj"]))


class S3(unittest.TestCase):
    """FG-RESET-001 pre-main step 3 (docs/fg_reset_001_s3_prereg.md)."""

    def _R(self, days=365):
        tr = np.zeros((days, fp.N_STATE))
        tr[:, fp.I_S] = [60.0, 80.0, 100.0]
        return dict(traj=tr)

    def test_test_formula_and_crn(self):
        R = self._R()
        t = fe.standard_test(R, 2, fc.SEED, "A")
        sig = math.sqrt(math.log1p(fe.TEST_CV ** 2))
        z = fe.bv.CRN(fc.SEED, 2).z("eval_test", "A", "bench", 13)
        self.assertAlmostEqual(t["bench"]["values"][13], 60.0 * math.exp(sig * z - 0.5 * sig * sig), places=12)
        self.assertEqual(t, fe.standard_test(R, 2, fc.SEED, "A"))                       # reproducible
        self.assertNotEqual(t["bench"]["values"][0], fe.standard_test(R, 2, fc.SEED, "B")["bench"]["values"][0])
        self.assertEqual(fe.standard_test(R, 2, fc.SEED, "A", shared=True), fe.standard_test(R, 2, fc.SEED, "B", shared=True))
        self.assertEqual(fe.standard_test(R, 2, fc.SEED, "A", cv=0.0)["squat"]["values"][26], 80.0)   # cv 0 = latent

    def test_short_run_and_bad_cv(self):
        t = fe.standard_test(self._R(100), 1, fc.SEED, "A")
        self.assertIsNone(t["bench"]["values"][52])
        self.assertIsNone(t["bench"]["delta"])
        with self.assertRaises(ValueError):
            fe.standard_test(self._R(), 1, fc.SEED, "A", cv=-0.1)


if __name__ == "__main__":
    unittest.main()


class R5(unittest.TestCase):
    """FG-RESET-001-R5 (docs/fg_reset_001_r5_prereg.md)."""
    DAYS = 21

    @classmethod
    def setUpClass(cls):
        import fg_r3_checks as c3
        sym, beh = fe.r5_reference()
        cls.idx, cls.P = c3.first_ok(sym, beh)

    def _run(self, items, worlds=("A", "B"), days=None, **over):
        kw = dict(decomposition="all_accept", decomposition_domain={}, J_eff_domain=dict(energy=1.0, protein=1.0))
        kw.update(over)
        sym, beh = fe.r5_reference(**kw)
        g = lambda I, store, now, week, ps: [dict(it, item_id=f"w{week}-{k}") for k, it in enumerate(items)]
        return [fe.simulate_world(self.P, self.idx, w, sym, beh, fc.SEED, days=days or self.DAYS, guidance_fn=g, keep_events=True)
                for w in worlds]

    def test_reference_values_from_estimates(self):
        import json as _j
        with open(fe.R5_EST) as f:
            r5 = _j.load(f)
        sym, beh = fe.r5_reference()
        self.assertEqual(beh.pi_A_rule, r5["psi_A"]["selected_rule"])
        self.assertAlmostEqual(beh.psi_A, r5["psi_A"]["psi_A"])
        self.assertAlmostEqual(beh.iso_compensation, r5["nutrition"]["compensation"]["c"])
        self.assertAlmostEqual(beh.psi_A_sleep, r5["sleep"]["psi_A_sleep"])
        self.assertTrue(fe.run_gate(sym, beh)["results_reportable"])

    def test_exec_gap_direction(self):
        tr = self.P["traits"]
        crn = fe.bv.CRN(fc.SEED, self.idx)
        pb = fe.bv.base_plan(tr, 3, crn, fe.bv.BehaviourParamsV2())
        std = min(7.0, tr.n_plan_mean)
        p = fe.bv.BehaviourParamsV2(psi_A=0.6, pi_A_rule="exec_gap")
        below = fe.bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=std - 0.5, sleep_mean_h=None), tr, 3, crn, p)
        self.assertAlmostEqual(below.exec_gap_close, 0.6)
        self.assertEqual(below.train_days, pb.train_days)                       # the own standard is not moved
        self.assertGreater(fe.bv.p_exec_week(tr, below), tr.p_exec)
        eq = fe.bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=std, sleep_mean_h=None), tr, 3, crn, p)
        self.assertEqual((eq.exec_gap_close, eq.train_days), (0.0, pb.train_days))
        above = fe.bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=std + 2, sleep_mean_h=None), tr, 3, crn,
                             fe.bv.BehaviourParamsV2(psi_A=1.0, pi_A_rule="exec_gap"))
        self.assertEqual(above.exec_gap_close, 0.0)
        self.assertEqual(len(above.train_days), max(1, len(pb.train_days) - (1 if len(pb.train_days) > 1 else 0)))
        nc = fe.bv.self_plan(pb, dict(status="valid", sessions_4wk_mean=std + 2, sleep_mean_h=None), tr, 3, crn,
                          fe.bv.BehaviourParamsV2(psi_A=1.0, pi_A_rule="exec_gap", pi_A_coast=False))
        self.assertEqual(nc.train_days, pb.train_days)

    def test_world0_equals_A_without_analytics_and_A_executes_superset(self):
        z, a = self._run([], worlds=("0", "A"), days=56, psi_A=0.0)
        self.assertTrue(np.array_equal(z["traj"], a["traj"]))
        z, a = self._run([], worlds=("0", "A"), days=56)
        sz = {e["started_at"] for e in z["event_rows"] if e["table"] == "WorkoutSession"}
        sa = {e["started_at"] for e in a["event_rows"] if e["table"] == "WorkoutSession"}
        self.assertTrue(len(sa) >= len(sz))

    def test_isocaloric_item_with_compensation(self):
        c = fe.r5_reference()[1].iso_compensation
        A, B = self._run([R4._prot(energy_neutral=True)])
        d = [(a, b) for a, b in zip(A["u_log"], B["u_log"]) if b["nut_rule"] is not None]
        self.assertTrue(d)
        for a, b in d:
            self.assertTrue(b["nut_rule"].startswith("isocaloric:c="))
            dP = 4 * (b["P_g"] - a["P_g"])
            self.assertAlmostEqual(b["E_macro_kcal"] - a["E_macro_kcal"], (1 - c) * dP, places=6)
            self.assertAlmostEqual(b["C_g"] * 4 / (b["F_g"] * 9), a["C_g"] * 4 / (a["F_g"] * 9), places=6)
            self.assertAlmostEqual((a["C_g"] * 4 + a["F_g"] * 9) - (b["C_g"] * 4 + b["F_g"] * 9), c * dP, places=6)
        A1, B1 = self._run([R4._prot(energy_neutral=True)], iso_compensation=1.0)       # c = 1 reproduces R4 exactly
        for a, b in [(a, b) for a, b in zip(A1["u_log"], B1["u_log"]) if b["nut_rule"] is not None]:
            self.assertAlmostEqual(b["E_macro_kcal"], a["E_macro_kcal"], places=6)
            self.assertEqual(b["nut_rule"], "isocaloric")

    def test_compensation_not_applied_to_additive_or_energy_target(self):
        A, B = self._run([R4._energy(-0.10), R4._prot(energy_neutral=True)])
        for a, b in [(a, b) for a, b in zip(A["u_log"], B["u_log"]) if b["nut_rule"] is not None]:
            self.assertEqual(b["nut_rule"], "within_energy_target")
            self.assertAlmostEqual(b["E_macro_kcal"], 0.9 * a["E_macro_kcal"], places=6)

    def test_null_guidance_A_equals_B(self):
        sym, beh = fe.r5_reference(J_eff_domain={d: 0.0 for d in fe.r5_reference()[1].J_eff_domain})
        A = fe.simulate_world(self.P, self.idx, "A", sym, beh, fc.SEED, days=56)
        B = fe.simulate_world(self.P, self.idx, "B", sym, beh, fc.SEED, days=56)
        self.assertTrue(np.array_equal(A["traj"], B["traj"]))

    def test_synthesis_arithmetic(self):
        import fg_r5_estimate as e
        d, se = e.van_hoye_contrasts()["MVPA"]["post"]["DG-MIG"]
        self.assertAlmostEqual(d, -0.0326, places=3)
        o = e.r3.dN_obs()
        pr = e.pool([o["krukowski"], o["suzuki"]])
        self.assertAlmostEqual(pr["fixed"], o["pooled"], places=9)   # R3 pooled target reproduced (Krukowski + Suzuki)
        n = e.nutrition_block()
        self.assertAlmostEqual(n["compensation"]["c"], 1 - 115.3 / 116.8, places=6)


class R5r(unittest.TestCase):
    """FG-RESET-001-R5 supplementary pass (docs/fg_reset_001_r5_prereg_rev.md)."""

    def test_reference_values_from_estimates(self):
        with open(fe.R5R_EST) as f:
            r = json.load(f)
        sym, beh = fe.r5r_reference()
        Js = r["J_sessions"]["J_sessions"]
        self.assertAlmostEqual(beh.psi_A, r["psi_A"]["psi_A"])
        self.assertEqual(beh.pi_A_rule, "exec_gap")
        for d in ("sessions", "sets", "load", "reps", "exercise"):
            self.assertAlmostEqual(beh.J_eff_domain[d], Js)
        self.assertAlmostEqual(beh.J_eff_domain["energy"], r["nutrition"]["J_E"]["value"])
        self.assertTrue(fe.run_gate(sym, beh)["results_reportable"])
        _, b0 = fe.r5r_reference(J_content=0.0)
        self.assertEqual([b0.J_eff_domain[d] for d in ("sets", "load", "reps", "exercise")], [0.0] * 4)
        self.assertAlmostEqual(b0.J_eff_domain["sessions"], Js)
        self.assertEqual(fe.r5r_reference(psi_A=0.3)[1].psi_A, 0.3)          # overrides reach the reference

    def test_kernel_and_null(self):
        import fg_r3_checks as c3
        sym, beh = fe.r5r_reference()
        for d in beh.J_eff_domain:
            p, Jn = beh.kernel(d)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
            self.assertAlmostEqual(float((p[0] + p[1]) * Jn), beh.J_eff_domain[d], places=12)
        i, P = c3.first_ok(sym, beh)
        s0, b0 = fe.r5r_reference(J_eff_domain={d: 0.0 for d in beh.J_eff_domain})
        A = fe.simulate_world(P, i, "A", s0, b0, fc.SEED, days=56)
        B = fe.simulate_world(P, i, "B", s0, b0, fc.SEED, days=56)
        self.assertTrue(np.array_equal(A["traj"], B["traj"]))

    def test_prescribed_plan_mc_and_gls_arithmetic(self):
        import fg_r5r_estimate as e
        self.assertEqual(e.m_gavanda(0.0), 0.0)
        self.assertGreater(e.m_gavanda(1.0), 0.0)
        n = e.nutrition()
        pts = [n["J_E"]["points"][k] for k in ("CALERIE_0_6", "CALERIE_6_24", "SMART_FB_6mo")]
        w = [1 / s ** 2 for _, s in pts]
        self.assertAlmostEqual(n["J_E"]["value"], sum(wi * m for wi, (m, _) in zip(w, pts)) / sum(w), places=12)
        self.assertAlmostEqual(n["SMART_J"]["FB"][0], 0.24 / n["goal_reduction"], places=12)


class S1(unittest.TestCase):
    """FG-RESET-001 pre-main step 1 (docs/fg_reset_001_s1_prereg.md)."""

    def test_reference_values_from_estimates(self):
        with open(fe.S1_EST) as f:
            r = json.load(f)
        sym, beh = fe.s1_reference()
        rv, en = r["revision"]["reference"], r["energy"]["reference"]
        self.assertEqual(beh.pi_A_rule, "revision")
        self.assertFalse(beh.pi_A_coast)
        self.assertAlmostEqual(beh.psi_A, rv["psi_A"])
        self.assertAlmostEqual(beh.theta_up, rv["theta_up"])
        self.assertAlmostEqual(beh.theta_down, rv["theta_down"])
        self.assertAlmostEqual(beh.J_time["energy"]["kappa"], en["kappa"])
        self.assertAlmostEqual(beh.J_eff_domain["sessions"], r["J_sessions"]["value"])      # J_sessions 0.90 kept
        self.assertTrue(fe.run_gate(sym, beh)["results_reportable"])
        self.assertEqual(fe.s1_reference(J_content=0.8)[1].J_eff_domain["load"], 0.8)
        self.assertEqual(fe.s1_reference(theta_up=0.55)[1].status["theta_up"], "scenario")

    def test_shape_and_integral_mean(self):
        from scipy import integrate
        J0, Ji, tau = 0.9, 0.3, 5.0
        for a, b in ((0, 6), (6, 12), (12, 18), (18, 24)):
            q = integrate.quad(lambda t: Ji + (J0 - Ji) * math.exp(-t / tau), a, b)[0] / (b - a)
            self.assertAlmostEqual(fe.integral_mean(a, b, J0, Ji, tau), q, places=12)
        r, t = 0.25, 6.0
        m = integrate.quad(lambda x: fe.shape_s(x, r, t), 0, 6)[0] / 6
        self.assertAlmostEqual(m, 1.0, places=10)                                         # s normalised to mean 1 over 0-6 months
        _, beh = fe.s1_reference(J_time=dict(energy=dict(kappa=0.2, r_inf=r, tau_m=t)))
        self.assertAlmostEqual(beh.J_eff_at("energy", 10), 0.2 * fe.shape_s(fe.month_of_week(10), r, t), places=12)
        self.assertGreater(beh.J_eff_at("energy", 0), beh.J_eff_at("energy", 50))
        p, Jn = beh.kernel("energy", 10)
        self.assertAlmostEqual(float((p[0] + p[1]) * Jn), beh.J_eff_at("energy", 10), places=12)

    def test_revision_transition(self):
        p = bv.BehaviourParamsV2(theta_up=0.4, theta_down=0.4)
        self.assertEqual(bv.revision_probs(3.0, 3.0, p), (0.4, 0.6, 0.0))                 # success -> raise
        up, st, dn = bv.revision_probs(3.0, 2.5, p)
        self.assertAlmostEqual(dn, 0.2)                                                   # failure, |d| = 0.5 -> 0.4 * 0.5
        self.assertEqual(bv.revision_probs(7.0, 7.0, p)[0], 0.0)                          # cap 7
        self.assertEqual(bv.revision_probs(1.0, 0.0, p)[2], 0.0)                          # floor 1
        crn = bv.CRN(1, 0)
        self.assertEqual(bv.revise_standard(3.0, None, crn, 1, p), 3.0)                   # no Insight -> unchanged
        self.assertEqual(bv.revise_standard(3.0, dict(status="insufficient"), crn, 1, p), 3.0)

    def test_B_without_items_equals_A_and_world0_unchanged(self):
        import fg_r3_checks as c3
        sym, beh = fe.s1_reference()
        i, P = c3.first_ok(sym, beh)
        A = fe.simulate_world(P, i, "A", sym, beh, fc.SEED, days=70)
        B = fe.simulate_world(P, i, "B", sym, beh, fc.SEED, days=70, guidance_fn=lambda *a: [])
        self.assertTrue(np.array_equal(A["traj"], B["traj"]))
        sr, br = fe.r5r_reference()
        self.assertTrue(np.array_equal(fe.simulate_world(P, i, "0", sym, beh, fc.SEED, days=70)["traj"],
                                       fe.simulate_world(P, i, "0", sr, br, fc.SEED, days=70)["traj"]))

    def test_null_overrides_time_path(self):
        import fg_r3_checks as c3
        sym, beh = fe.s1_reference()
        s0, b0 = fe.s1_reference(J_eff_domain={d: 0.0 for d in beh.J_eff_domain})
        self.assertEqual(b0.J_time, {})
        self.assertEqual(b0.J_eff_at("energy", 3), 0.0)
        i, P = c3.first_ok(s0, b0)
        A = fe.simulate_world(P, i, "A", s0, b0, fc.SEED, days=56)
        B = fe.simulate_world(P, i, "B", s0, b0, fc.SEED, days=56)
        self.assertTrue(np.array_equal(A["traj"], B["traj"]))
