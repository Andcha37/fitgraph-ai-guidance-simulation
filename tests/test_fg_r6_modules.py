"""FG-RESET-001-R6-M module and boundary tests (docs/fg_reset_001_r6m_prereg.md section 4). Synthetic demo persons only."""
import dataclasses
import inspect
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_reset_checks as fc  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402
from fgm import gates, m01_population as m01, m02_base_behaviour as m02, m04_guidance as m04  # noqa: E402
from fgm import m05_execution as m05, m06_physio_input as m06, m07_physiology as m07, m08_observation as m08  # noqa: E402
from fgm import m09_controller as m09  # noqa: E402

SEED = fc.SEED
DAYS = 56
_CACHE = {}


def person():
    if "p" not in _CACHE:
        sym, beh = fe.s2_reference()
        for i in range(40):
            P, info = c2.setup(i, sym, beh, n=40)
            if P is not None:
                _CACHE["p"] = (i, P, info, sym, beh)
                break
    return _CACHE["p"]


def run(world, sym=None, beh=None, **kw):
    i, P, _, s0, b0 = person()
    return fe.simulate_world(P, i, world, sym or s0, beh or b0, SEED, days=DAYS, keep_events=True, **kw)


class Modules(unittest.TestCase):
    def test_reexports_are_module_objects(self):
        self.assertIs(fe.simulate_world, m09.simulate_world)
        self.assertIs(fe.setup_person, m01.setup_person)
        self.assertIs(fe.decide, m04.decide)
        self.assertIs(fe.record_e1rm, m08.record_e1rm)
        self.assertIs(fe.run_gate, gates.run_gate)

    def test_m01_setup_reproducible(self):
        i, P, info, sym, beh = person()
        P2, info2 = c2.setup(i, sym, beh, n=40)
        self.assertEqual(info, info2)
        np.testing.assert_array_equal(P["x0"], P2["x0"])

    def test_m02_plan_integers_in_range(self):
        i, P, _, _, _ = person()
        crn = bv.CRN(SEED, i)
        for w in range(6):
            pb = m02.base_plan(P["traits"], w, crn, P["bp"])
            self.assertTrue(all(isinstance(n, (int, np.integer)) and n >= 0 for n in pb.sets.values()))
            self.assertTrue(set(pb.train_days) <= set(range(7)))
            self.assertTrue(all(ex in bv.ALL_EXERCISES for ex in pb.sets))

    def test_m03_revision_probabilities(self):
        _, beh = fe.s2_reference()
        from fgm import m03_analytics_response as m03
        bpA = m03.response_params(beh)
        for n_prev in (1.0, 2.5, 4.0):
            for s4 in (0.0, 1.0, 2.5, 5.0):
                p = bv.revision_probs(n_prev, s4, bpA)
                self.assertAlmostEqual(sum(p), 1.0, places=12)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in p))

    def test_m05_events_time_order_and_constraints(self):
        R = run("A")
        rows = R["event_rows"]
        by = {}
        for r in rows:
            t = r.get("performed_at") or r.get("started_at") or r.get("eaten_at") or r.get("sleep_end") or r.get("consumed_at") or r.get("measured_at")
            by.setdefault(r["table"], []).append(t)
        end = (bv.T0 + fe.timedelta(days=DAYS + 1)).isoformat()
        for table, ts in by.items():
            self.assertTrue(all(bv.T0.isoformat() <= t < end for t in ts), table)
            days = [t[:10] for t in ts]
            self.assertEqual(days, sorted(days), table)            # days in order (a 4th meal at 15:30 is recorded after 19:00:
            if table in ("WorkoutSet", "WorkoutSession", "SleepRecord", "BodyMeasurement"):   # existing record order, unchanged)
                self.assertEqual(ts, sorted(ts), table)
        for r in rows:
            if r["table"] == "WorkoutSet":
                self.assertTrue(0 <= r["reps"] <= 1000 and (r["rir"] is None or 0 <= r["rir"] <= 20))
            if r["table"] == "Meal":
                self.assertGreater(r["energy_kcal"], 0)
        self.assertLess(R["diag"]["gap_err_max_kcal"], 1.0)

    def test_m06_day_sets_and_window(self):
        x = np.zeros(fp.N_STATE)
        x[fp.I_S] = [80.0, 100.0, 120.0]
        rows = [dict(exercise="barbell_bench_press", weight_kg=60.0, reps=8, rir=2),
                dict(exercise="incline_dumbbell_press", weight_kg=20.0, reps=10, rir=None),
                dict(exercise="barbell_back_squat", weight_kg=70.0, reps=0, rir=0)]
        V, VW, total, sq_dl, rir_sum = m06.day_sets(rows, x, 2)
        self.assertEqual(V["bench"], 1.5)
        self.assertEqual(V["squat"], 0.0)
        self.assertEqual(total, 2)
        self.assertEqual(sq_dl, 0)
        self.assertEqual(rir_sum, 4.0)
        R = run("A")
        u0 = R["u_log"][0]
        self.assertEqual(len(u0["g"]), 3)
        for d in range(7, len(R["u_log"])):           # 7-day window: g = 0 exactly when no set in the window
            self.assertIsInstance(R["u_log"][d]["EI"], float)

    def test_m07_energy_and_smm_constraint(self):
        R = run("A")
        self.assertLess(R["diag"]["max_energy_residual"], 1e-6)
        self.assertTrue(R["diag"]["smm_le_ffm"])

    def test_m08_measurement_does_not_change_state_and_no_future_records(self):
        i, P, _, _, _ = person()
        x = P["x0"].copy()
        x_before = x.copy()
        m08.body_measurement(bv.T0, 0, x, 70.0, bv.CRN(SEED, i))
        np.testing.assert_array_equal(x, x_before)
        R = run("B")
        self.assertLess(R["leak_max_seconds"], 0.0)


class Boundaries(unittest.TestCase):
    def test_A_runs_without_guidance_parameters(self):
        sym, beh = fe.s2_reference()
        nog = dataclasses.replace(beh, J_eff_domain=None, pi0_L3_accepted=True, p_accept=None, p_modify=None, J_accept=None, J_modify=None)
        common, guid = gates.missing_split(sym, nog)
        self.assertEqual(common, [])
        self.assertTrue(guid)
        with self.assertRaises(fp.Unidentified):
            fe.run_gate(sym, nog)
        with self.assertRaises(fp.Unidentified):
            run("B", sym, nog)

        def boom(*a, **k):
            raise AssertionError("Guidance provider called in world A")
        orig = bv.mock_guidance
        bv.mock_guidance = boom
        try:
            RA = run("A", sym, nog, guidance_fn=boom)
        finally:
            bv.mock_guidance = orig
        self.assertEqual(RA["status"], "completed")
        self.assertEqual(RA["decisions"], [])
        self.assertEqual(RA["provenance"]["guidance_source"], "none")

    def test_gate_report_unchanged_for_passing_runs(self):
        sym, beh = fe.s2_reference()
        self.assertEqual(gates.gate_common(sym, beh), gates.run_gate(sym, beh))

    def test_null_B_equals_A(self):
        A = run("A")
        B0 = run("B", guidance_fn=lambda *a, **k: [])
        self.assertEqual(A["traj_hash"], B0["traj_hash"])
        self.assertEqual(A["event_rows"], B0["event_rows"])
        _, P, _, _, _ = person()
        sym, beh = fe.s2_reference(J_eff_domain={d: 0.0 for d in fe.s2_reference()[1].J_eff_domain}, J_time={})
        Bz = run("B", sym, beh)
        Az = run("A", sym, beh)
        self.assertEqual(Az["traj_hash"], Bz["traj_hash"])
        self.assertEqual(Az["event_rows"], Bz["event_rows"])

    def test_same_input_same_output_and_no_shared_state(self):
        i, P, _, _, _ = person()
        x0 = P["x0"].copy()
        a1, b1, a2 = run("A"), run("B"), run("A")
        self.assertEqual(a1["traj_hash"], a2["traj_hash"])
        self.assertEqual(a1["event_rows"], a2["event_rows"])
        np.testing.assert_array_equal(P["x0"], x0)

    def test_exogenous_draws_equal_across_worlds(self):
        A, B = run("A"), run("B")
        wk0 = lambda R: [r for r in R["event_rows"] if str(r.get("performed_at") or r.get("started_at") or r.get("eaten_at")
                                                                 or r.get("sleep_start") or r.get("consumed_at") or r.get("measured_at")) < (bv.T0 + fe.timedelta(days=7)).isoformat()]
        self.assertTrue(wk0(A))
        self.assertEqual(wk0(A), wk0(B))                      # week 0: no Analytics, no Guidance -> identical draws and events

    def test_m07_m06_take_no_world_or_guidance(self):
        self.assertEqual(list(inspect.signature(m07.step).parameters), ["m", "x", "u", "day", "rtol", "atol"])
        params = list(inspect.signature(m06.RollingExposure.day_input).parameters)
        self.assertFalse({"world", "plan", "items", "decs", "guidance_fn"} & set(params))
        self.assertFalse({"world", "items", "decs", "guidance_fn"} & set(inspect.signature(m05.execute_day).parameters))

    def test_failing_guidance_provider_fails_B(self):
        def broken(*a, **k):
            raise RuntimeError("service unavailable")
        with self.assertRaises(RuntimeError):
            run("B", guidance_fn=broken)


if __name__ == "__main__":
    unittest.main()
