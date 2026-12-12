"""R6-C tests (docs/fg_reset_001_r6c_prereg.md sections 2.3, 3, 4.4, 5): C1 Guidance load once, C2 protein in recorded weight,
C3 feasible initial frequency / PAL, null B = A. Synthetic demo population only."""
import os
import sys
import unittest
from datetime import timedelta
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import behaviour_v2 as bv  # noqa: E402
import fg_r2_checks as c2  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import p3_005_params as pp  # noqa: E402
import strength_eval as se  # noqa: E402
from fgm import m01_population as m01  # noqa: E402
from fgm import m02_base_behaviour as m02  # noqa: E402
from fgm import m04_guidance as m04  # noqa: E402

SEED = c2.SEED
BENCH = "barbell_bench_press"


def _person(sym, beh, want_bench=True, start=0):
    for i in range(start, 40):
        P, _ = c2.setup(i, sym, beh, n=40)
        if P is not None and (not want_bench or "bench" in P["traits"].lifts_done):
            return i, P
    raise RuntimeError("no person")


def _item(week, tv, direction, magnitude, unit, value=None, **kw):
    return dict(item_id=f"w{week}-t-{tv}-{kw.get('k', 0)}", domain=kw.get("domain", "load"), target_var=tv, direction=direction,
                magnitude=magnitude, unit=unit, value=value, valid_days=7, constraints=kw.get("constraints", {}), source="test")


def _forced(n_days, J, items_fn):
    """Patches: n_days planned days every week, every planned day executed, decisions with a fixed J."""
    orig_base = m02.base_plan

    def base(tr_w, week, crn, bp):
        p = orig_base(tr_w, week, crn, bp)
        p.train_days = bv.spread_days(n_days, 0)
        return p

    def decide(item, week, crn, beh):
        return dict(item_id=item["item_id"], D="accept" if J > 0 else "reject", J=float(J), plan_changed=J > 0,
                    start_weekday=0 if J > 0 else None)
    return [mock.patch.object(m02, "base_plan", base), mock.patch.object(bv, "p_exec_week", lambda tr, plan: 1.0),
            mock.patch.object(m04, "decide", decide)], items_fn


def _run(P, i, world, sym, beh, patches, guidance_fn, days):
    for p in patches:
        p.start()
    try:
        return fe.simulate_world(P, i, world, sym, beh, SEED, days=days, guidance_fn=guidance_fn, keep_events=True)
    finally:
        for p in patches:
            p.stop()


def _week_loads(R, ex, week):
    return [w for d, e, w, why in R["load_trace"] if e == ex and d // 7 == week]


class C1Load(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sym, cls.beh = fe.r6c_reference(c2=False, c3=False)
        cls.symS, cls.behS = fe.s2_reference()
        cls.i, cls.P = _person(cls.sym, cls.beh)

    def _g(self, tv, direction, mag, unit, value=None, week=2):
        def fn(I_mock, store, now, wk, ps):
            return [_item(wk, tv, direction, mag, unit, value)] if wk == week else []
        return fn

    def test_relative_once_all_frequencies_and_J(self):
        for n in (1, 2, 3, 7):
            for J in (0.5, 1.0):
                for direction in ("increase", "decrease"):
                    patches, fn = _forced(n, J, None)
                    R = _run(self.P, self.i, "B", self.sym, self.beh, patches, self._g(f"load_{'bench'}", direction, 0.05, "relative"), 28)
                    dec = [d for d in R["decisions"] if d["week"] == 2][0]
                    self.assertEqual(dec["c1"]["status"], "fixed")
                    c = dec["c1"]
                    s = 1 if direction == "increase" else -1
                    self.assertAlmostEqual(c["w_G"], (1 + s * 0.05) * c["w_ref"])
                    self.assertEqual(c["w_star"], se.round_plate((1 - J) * c["w_self"] + J * c["w_G"]))
                    loads = _week_loads(R, BENCH, 2)
                    self.assertEqual(len(loads), n, (n, J))
                    self.assertTrue(all(w == c["w_star"] for w in loads), (n, J, loads, c))
                    whys = [why for d, e, w, why in R["load_trace"] if e == BENCH and d // 7 == 2]
                    self.assertTrue(all(y == "guidance_fixed" for y in whys))
                    # the following week has no item: the self rule from the record
                    self.assertTrue(all(y != "guidance_fixed" for d, e, w, y in R["load_trace"] if d // 7 == 3))

    def test_existing_path_compounds(self):
        """The S2 path (switch off) re-applies the relative change at every session (the defect C1 removes)."""
        patches, _ = _forced(3, 1.0, None)
        R = _run(self.P, self.i, "B", self.symS, self.behS, patches, self._g("load_bench", "decrease", 0.10, "relative"), 28)
        loads = _week_loads(R, BENCH, 2)
        self.assertEqual(len(loads), 3)
        self.assertLess(loads[-1], loads[0])          # 2nd and 3rd sessions reduce again from the already reduced record

    def test_absolute_and_reject(self):
        patches, _ = _forced(3, 0.5, None)
        R = _run(self.P, self.i, "B", self.sym, self.beh, patches, self._g(f"load_abs_ex:{BENCH}", "increase", 10.0, "kg", value=60.0), 28)
        c = [d for d in R["decisions"] if d["week"] == 2][0]["c1"]
        self.assertEqual(c["w_star"], se.round_plate(0.5 * c["w_self"] + 0.5 * 60.0))
        self.assertTrue(all(w == c["w_star"] for w in _week_loads(R, BENCH, 2)))
        # J = 0: identical to no item (self rule)
        patches, _ = _forced(3, 0.0, None)
        R0 = _run(self.P, self.i, "B", self.sym, self.beh, patches, self._g(f"load_abs_ex:{BENCH}", "increase", 10.0, "kg", value=60.0), 28)
        patches, _ = _forced(3, 0.0, None)
        Rn = _run(self.P, self.i, "B", self.sym, self.beh, patches, lambda *a: [], 28)
        self.assertEqual(R0["traj_hash"], Rn["traj_hash"])
        self.assertEqual(R0["load_trace"], Rn["load_trace"])

    def test_missed_sessions_keep_wstar(self):
        """Execution probability < 1: sessions that happen in the week all use w*."""
        orig = m02.base_plan

        def base(tr_w, week, crn, bp):
            p = orig(tr_w, week, crn, bp)
            p.train_days = bv.spread_days(5, 0)
            return p

        def decide(item, week, crn, beh):
            return dict(item_id=item["item_id"], D="accept", J=1.0, plan_changed=True, start_weekday=0)
        ps = [mock.patch.object(m02, "base_plan", base), mock.patch.object(bv, "p_exec_week", lambda tr, plan: 0.5),
              mock.patch.object(m04, "decide", decide)]
        R = _run(self.P, self.i, "B", self.sym, self.beh, ps, self._g("load_bench", "increase", 0.05, "relative"), 28)
        c = [d for d in R["decisions"] if d["week"] == 2][0]["c1"]
        loads = _week_loads(R, BENCH, 2)
        self.assertTrue(all(w == c["w_star"] for w in loads))

    def test_conflict_and_missing_basis(self):
        def fn(I_mock, store, now, wk, ps):
            if wk == 2:
                return [_item(wk, "load_bench", "increase", 0.05, "relative", k=0),
                        _item(wk, f"load_abs_ex:{BENCH}", "increase", 5.0, "kg", value=50.0, k=1)]
            if wk == 0:
                return [_item(wk, "load_bench", "increase", 0.05, "relative", k=2)]
            return []
        patches, _ = _forced(3, 1.0, None)
        # items in week 0 need valid insight; call fix_loads directly for the no-record case
        R = _run(self.P, self.i, "B", self.sym, self.beh, patches, fn, 28)
        d2 = [d for d in R["decisions"] if d["week"] == 2]
        st = {d["target_var"]: d["c1"]["status"] for d in d2}
        self.assertEqual(st["load_bench"], "superseded")
        self.assertEqual(st[f"load_abs_ex:{BENCH}"], "fixed")
        self.assertTrue(all(w == 50.0 for w in _week_loads(R, BENCH, 2)))
        store = bv.ObservedStore()
        it = _item(1, "load_bench", "increase", 0.05, "relative")
        dec = dict(item_id=it["item_id"], D="accept", J=1.0, plan_changed=True, start_weekday=0)
        tr = self.P["traits"]
        ps = bv.WeekPlan(train_days=[0, 2, 4], sets={BENCH: 3})
        out = m04.fix_loads(ps, ps, [it], [dec], store, bv.T0 + timedelta(days=7), tr, 2, self.P["BW0"])
        self.assertEqual(dec["c1"]["status"], "load_basis_missing")
        self.assertEqual(out.load_fixed, {})

    def test_parser_path(self):
        """FitGraph parser items (absolute load of a planned exercise, an added exercise with a stated load)."""
        import guidance_parser as gp
        patches, _ = _forced(3, 1.0, None)

        def fn(I_mock, store, now, wk, ps):
            if wk != 2:
                return []
            rec = dict(item_id="g1", type="next_session_plan", guidance_type="next_session", status="ok", title="t", summary="",
                       exercises=[dict(exercise="barbell_bench_press", recommended_option="recommended",
                                       options=[dict(key="recommended", weight_kg=57.5, reps=8, sets=3)]),
                                  dict(exercise="lat_pulldown", recommended_option="recommended",
                                       options=[dict(key="recommended", weight_kg=40.0, reps=10, sets=3)])])
            items, _log = gp.parse_items([rec], ps, gp.observed_reference(store, now), wk)
            return items
        R = _run(self.P, self.i, "B", self.sym, self.beh, patches, fn, 28)
        d2 = {d["target_var"]: d.get("c1") for d in R["decisions"] if d["week"] == 2}
        if f"load_abs_ex:{BENCH}" in d2:
            self.assertTrue(all(w == d2[f"load_abs_ex:{BENCH}"]["w_star"] for w in _week_loads(R, BENCH, 2)))
        if "add_ex:lat_pulldown" in d2:
            self.assertTrue(all(w == 40.0 for w in _week_loads(R, "lat_pulldown", 2)))
        self.assertTrue(d2, "parser produced no item")


class C2Protein(unittest.TestCase):
    def test_recorded_weight_basis(self):
        store = bv.ObservedStore()
        mon = bv.T0 + timedelta(days=14)
        self.assertEqual(m04.recorded_weight(store, mon, 77.0), (77.0, "initial"))
        store.add("BodyMeasurement", dict(measured_at=bv.T0 + timedelta(days=7, hours=7), weight_kg=80.0))
        store.add("BodyMeasurement", dict(measured_at=mon + timedelta(hours=7), weight_kg=90.0))     # after the decision
        self.assertEqual(m04.recorded_weight(store, mon, 77.0), (80.0, "recorded"))
        self.assertEqual(m04.recorded_weight(store, mon + timedelta(days=7), 77.0), (90.0, "recorded"))
        it = _item(2, "protein_g_per_kg", "increase", 1.6, "g/kg", value=1.6, domain="energy")
        dec = dict(item_id=it["item_id"], D="accept", J=1.0, plan_changed=True, start_weekday=0)
        plan = bv.WeekPlan(train_days=[0], sets={}, protein_mix=(1.0, 1.6))
        out = m04.protein_basis(plan, [it], [dec], store, mon + timedelta(days=7), 77.0)
        self.assertEqual(out.protein_bw, 90.0)
        self.assertEqual(dec["bw_ref"], 90.0)
        self.assertAlmostEqual(1.6 * 80.0, 128.0)
        self.assertAlmostEqual(1.6 * out.protein_bw, 144.0)

    def test_execution_uses_recorded_weight(self):
        sym, beh = fe.r6c_reference(c1=False, c3=False)
        i, P = _person(sym, beh, want_bench=False)

        def fn(I_mock, store, now, wk, ps):
            return [_item(wk, "protein_g_per_kg", "increase", 2.0, "g/kg", value=2.0, domain="energy",
                          constraints={"energy": "additive"})] if wk == 2 else []
        patches, _ = _forced(3, 1.0, None)
        R = _run(P, i, "B", sym, beh, patches, fn, 28)
        d = [x for x in R["decisions"] if x["week"] == 2][0]
        self.assertEqual(d["bw_basis"], "recorded")
        # day 14..20: protein g/day >= the target (increase item, additive, below the AMDR cap) or at the cap
        for u in R["u_log"][14:21]:
            Em = u["E_macro_kcal"]
            cap_g = pp.PROTEIN_AMDR_MAX * (Em - 4 * u["P_g"]) / (1 - pp.PROTEIN_AMDR_MAX) / 4.0
            self.assertTrue(u["P_g"] >= min(2.0 * d["bw_ref"], cap_g) - 1e-6 or u["P_g"] >= 2.0 * d["bw_ref"] - 1e-6)
            self.assertAlmostEqual(u["E_macro_kcal"], 4 * u["P_g"] + 4 * u["C_g"] + 9 * u["F_g"], places=6)
        ev = [e for e in R["item_evaluations"] if e["week"] == 2][0]
        self.assertEqual(ev["target"], 2.0)

    def test_switch_off_is_bw0(self):
        sym, beh = fe.s2_reference()
        i, P = _person(sym, beh, want_bench=False)

        def fn(I_mock, store, now, wk, ps):
            return [_item(wk, "protein_g_per_kg", "increase", 2.0, "g/kg", value=2.0, domain="energy")] if wk == 2 else []
        patches, _ = _forced(3, 1.0, None)
        R = _run(P, i, "B", sym, beh, patches, fn, 21)
        self.assertNotIn("bw_ref", [x for x in R["decisions"] if x["week"] == 2][0])


class C3Initial(unittest.TestCase):
    def test_truncated_beta(self):
        from scipy import stats
        a = pp.P_EXEC_MEAN * pp.P_EXEC_KAPPA
        b = pp.P_EXEC_KAPPA - a
        rng = np.random.default_rng(1)
        for n0 in (3, 5, 6):
            v = np.array([bv.p_exec_truncated(a, b, n0, u) for u in rng.random(20000)])
            self.assertTrue(np.all(v >= n0 / 7.0) and np.all(v <= 1.0))
            lo = n0 / 7.0
            F = stats.beta.cdf(lo, a, b)
            ks = stats.kstest(v, lambda x: (stats.beta.cdf(x, a, b) - F) / (1 - F))
            self.assertGreater(ks.pvalue, 1e-3)
        self.assertEqual(bv.p_exec_truncated(a, b, 7, 0.3), 1.0)

    def test_make_traits_keeps_feasible_and_redraws(self):
        sym, beh = fe.r6c_reference()
        symS, behS = fe.s2_reference()
        n_red = 0
        for i in range(60):
            P, info = c2.setup(i, sym, beh, n=60)
            PS, infoS = c2.setup(i, symS, behS, n=60)
            if P is None:
                self.assertNotEqual(info.get("failure"), "habitual exercise energy exceeds PAL_total")
                continue
            tr = P["traits"]
            self.assertGreaterEqual(tr.p_exec, tr.n0 / 7.0)
            self.assertLessEqual(tr.n_plan_mean, 7.0 + 1e-12)
            self.assertEqual(tr.plan_shortfall, 0.0)
            self.assertGreaterEqual(P["delta_base"], 0.0)
            if PS is not None:
                if not tr.p_exec_redrawn:
                    self.assertEqual(tr.p_exec, PS["traits"].p_exec)
                else:
                    n_red += 1
                    self.assertLess(PS["traits"].p_exec, tr.n0 / 7.0)
                for k in ("sex", "age", "n0", "lifts_done", "sets_per_ex", "accessories", "sleep_mean_h", "caffeine_mg"):
                    self.assertEqual(getattr(tr, k), getattr(PS["traits"], k))
                self.assertEqual(P["S0"].tolist(), PS["S0"].tolist())
                self.assertEqual(P["M0"], PS["M0"])

    def test_pal_conditional(self):
        pal, st = m01.pal_conditional("M", 30, 0.0, 1.0, 0.5)
        self.assertEqual(st, "kept")
        pal, st = m01.pal_conditional("M", 30, -2.0, 1.60, 0.5)
        self.assertEqual(st, "redrawn")
        self.assertGreaterEqual(pal, 1.60)
        m, s = pp.PAL_HAN2023[("M", "20-39")]
        self.assertLessEqual(pal, m + s * pp.PAL_TRUNC_SD)
        pal, st = m01.pal_conditional("M", 30, 0.0, m + s * pp.PAL_TRUNC_SD + 0.01, 0.5)
        self.assertEqual(st, "infeasible")

    def test_f1_missing_within_sd_is_recorded_failure(self):
        sym, beh = fe.s2_reference()
        import fg_reset_checks as fc
        pop, opl, nut = fc.population(3)
        row = pop.iloc[0].to_dict()
        row["N_w_sd_alrC"] = None
        P, info = fe.setup_person(row, 0, SEED, sym, opl, nut, beh)
        self.assertIsNone(P)
        self.assertEqual(info["failure"], "composition_missing")

    def test_f2_caffeine_event_hour_none_is_recorded_failure(self):
        sym, beh = fe.s2_reference()
        import json
        import fg_reset_checks as fc
        pop, opl, nut = fc.population(3)
        row = pop.iloc[0].to_dict()
        row["caf_day_total_mg"] = 100.0
        row["caf_day_events"] = json.dumps([{"hour": None, "mg": 100.0}])
        P, info = fe.setup_person(row, 0, SEED, sym, opl, nut, beh)
        self.assertIsNone(P)
        self.assertEqual(info["failure"], "caffeine_event_hour_missing")
        row["caf_day_events"] = json.dumps([{"mg": 100.0}])      # key absent: the existing rule (9.0) is unchanged
        P, info = fe.setup_person(row, 0, SEED, sym, opl, nut, beh)
        self.assertNotEqual(info.get("failure"), "caffeine_event_hour_missing")


class NullBA(unittest.TestCase):
    def test_null_B_equals_A(self):
        sym, beh = fe.r6c_reference()
        i, P = _person(sym, beh)
        RA = fe.simulate_world(P, i, "A", sym, beh, SEED, days=56)
        RB = fe.simulate_world(P, i, "B", sym, beh, SEED, days=56, guidance_fn=lambda *a: [])
        self.assertEqual(RA["traj_hash"], RB["traj_hash"])
        self.assertEqual(RA["events"], RB["events"])

        def decide0(item, week, crn, beh_):
            return dict(item_id=item["item_id"], D="reject", J=0.0, plan_changed=False, start_weekday=None)
        with mock.patch.object(m04, "decide", decide0):
            RB0 = fe.simulate_world(P, i, "B", sym, beh, SEED, days=56)
        self.assertGreater(len(RB0["decisions"]), 0)
        self.assertEqual(RA["traj_hash"], RB0["traj_hash"])
        self.assertEqual(RA["load_trace"], RB0["load_trace"])


if __name__ == "__main__":
    unittest.main()
