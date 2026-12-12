"""FG-P3-005 / FG-P4-003 / FG-P5-002: pre-registered criteria C-F1..C-F9, C-P2..C-P6 (docs/validation_p3_005_prereg.md).

Synthetic demo persons only (generator fixture, no KNHANES).
"""
import json
import math
import sys
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import behaviour_v2 as bv  # noqa: E402
import p3_005_params as pp  # noqa: E402
import pilot_engine as pe  # noqa: E402
import strength_eval as se  # noqa: E402
import system_v3 as s3  # noqa: E402
from validity_guard import check_trajectory_v2  # noqa: E402

_CACHE = {}


def demo(n=4, seed=20261207):
    if n not in _CACHE:
        pop = pe.demo_population(n, seed)
        opl = json.load(open(pe.OPL))["fits"]
        lat = json.load(open(pe.LAT))
        _CACHE[n] = (pop, opl, lat, pe.residual_ranks(pop, opl))
    return _CACHE[n]


def person(i=1, bp=None, cfg=None, row_over=None, n=4):
    pop, opl, lat, zr = demo(n)
    row = pop.iloc[i].to_dict()
    row.update(row_over or {})
    bp = bp or bv.params_for("mid")
    cfg = cfg or pe.PhysioConfig(tau_M=26.0)
    P, info = pe.setup_person(row, i, cfg, bp, 1, zr[i], opl, lat)
    return P, info, bp, cfg


def evrows(r, table):
    return [e for e in r["event_rows"] if e["table"] == table]


# ---------------------------------------------------------------- F1 real Analytics -> pi_A
class F1Analytics(unittest.TestCase):
    def test_a_real_analytics_only_no_mock(self):
        P, _, bp, cfg = person()
        orig = bv.mock_analytics

        def spy(*a, **k):
            raise AssertionError("mock_analytics called in real-Analytics mode")
        bv.mock_analytics = spy
        try:
            ev = dict(analyses=dict(training_volume=dict(results=dict(weeks=[dict(sessions=1, has_records=True, partial=False)])),
                                    sleep_records=dict(results=dict(sleep_avg_min_7d=360))))
            r = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=21, analytics_fn=lambda w, s, n, k: dict(evidence=ev), guidance_on=False)
        finally:
            bv.mock_analytics = orig
        self.assertEqual({x["status"] for x in r["insight_log"]}, {"valid"})
        self.assertEqual({x["source"] for x in r["insight_log"]}, {"fitgraph_analytics"})
        self.assertEqual(r["provenance"]["analytics_source"], "fitgraph_analytics")

    def test_b_status_and_error_no_fallback(self):
        self.assertEqual(bv.insight_from_evidence(None)["status"], "missing")
        self.assertEqual(bv.insight_from_evidence(dict(analyses={}))["status"], "insufficient")
        self.assertEqual(bv.insight_from_evidence(None, error="boom")["status"], "error")
        P, _, bp, cfg = person()

        def bad(*a):
            raise RuntimeError("db down")
        r = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=14, analytics_fn=bad, guidance_on=False)
        self.assertEqual({x["status"] for x in r["insight_log"]}, {"error"})
        r0 = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=14, analytics_fn=lambda *a: dict(evidence=None), guidance_on=False)
        self.assertEqual(r["traj_hash"], r0["traj_hash"])      # error == missing: no reaction, no mock substitute

    def test_c_sessions_feature_moves_pi_A(self):
        P, _, _, _ = person()
        tr = P["traits"]
        bp = bv.params_for("mid", psi_A=1.0)
        crn = bv.CRN(1, 1)
        base = bv.WeekPlan(train_days=[0, 3], sets={"leg_press": 3})

        def ev(sess):
            return dict(analyses=dict(training_volume=dict(results=dict(weeks=[dict(sessions=sess, has_records=True, partial=False)] * 4))))
        low = bv.self_plan(base, bv.insight_from_evidence(ev(max(0, tr.n0 - 2))), tr, 3, crn, bp)
        high = bv.self_plan(base, bv.insight_from_evidence(ev(tr.n0 + 1)), tr, 3, crn, bp)
        self.assertEqual(len(low.train_days), 3)
        self.assertEqual(len(high.train_days), 2)

    def test_d_week0_identical_and_null(self):
        P, _, _, cfg = person()
        bp = bv.params_for("null")
        a = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=56)
        b = pe.simulate_world(P, 1, "B", bp, cfg, 1, days=56)
        self.assertEqual(a["traj_hash"], b["traj_hash"])
        self.assertEqual(a["insight_log"][0], b["insight_log"][0])


# ---------------------------------------------------------------- F2 nutrition
class F2Nutrition(unittest.TestCase):
    def test_a_composition_reaches_meals_and_CI(self):
        out = {}
        for tag, shares in (("lowC", (0.40, 0.20, 0.40)), ("highC", (0.65, 0.15, 0.20))):
            over = dict(N_usual_share_C=shares[0], N_usual_share_P=shares[1], N_usual_share_F=shares[2])
            P, info, bp, cfg = person(row_over=over)
            r = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=28, keep_events=True)
            meals = evrows(r, "Meal")
            carbs = sum(m["carbs_g"] * 4 for m in meals) / sum(m["energy_kcal"] for m in meals)
            self.assertTrue(all(m["carbs_g"] > 0 and m["protein_g"] > 0 and m["fat_g"] > 0 for m in meals))
            self.assertLess(r["diag"]["meal_sum_err_max"], 0.06)
            out[tag] = (carbs, info["EI_b"], P["model"].base.CI_b)
        self.assertGreater(out["highC"][0], out["lowC"][0] + 0.15)
        self.assertGreater(out["highC"][2] / out["highC"][1], out["lowC"][2] / out["lowC"][1] + 0.15)

    def test_d_protein_target_feasible(self):
        P, _, bp, cfg = person()
        plan_fn = bv.apply_guidance
        it = dict(item_id="p", target_var="protein_g_per_kg", value=3.0, magnitude=3.0, direction="increase", domain="energy")
        def ap(plan_self, items, decisions, *a, **k):
            return plan_fn(plan_self, items + [it], decisions + [dict(J=1.0, start_weekday=0)], *a, **k)
        bv.apply_guidance = ap
        try:
            r = pe.simulate_world(P, 1, "B", bp, cfg, 1, days=28, keep_events=True)
        finally:
            bv.apply_guidance = plan_fn
        meals = evrows(r, "Meal")
        self.assertTrue(all(m["carbs_g"] > 0 and m["fat_g"] > 0 for m in meals))
        self.assertTrue(all(m["protein_g"] * 4 <= 0.35 * m["energy_kcal"] + 0.5 for m in meals))
        self.assertGreater(r["diag"].get("protein_capped_days", 0), 0)        # the target path was exercised

    def test_b_missing_composition_reported(self):
        P, info, _, _ = person(row_over=dict(N_usual_share_C=float("nan")))
        self.assertIsNone(P)
        self.assertTrue(info["failure"].startswith("composition_missing"))

    def test_c_variance_split(self):
        b, w = pp.split_variance(0.2, 3.0)
        self.assertAlmostEqual(w + b, 0.2)
        self.assertAlmostEqual(w / b, 3.0)
        pop, *_ = demo()
        self.assertTrue((pop["N_w_sd_logE"] > 0).all())
        self.assertIn("N_usual_scope", pop.columns)


# ---------------------------------------------------------------- F3 executed vs planned frequency
class F3Frequency(unittest.TestCase):
    def test_executed_mean_equals_n0(self):
        bp = bv.params_for("mid")
        for n0 in range(1, 8):
            for pex in (0.6, 0.85, 0.95):
                tr = bv.PersonTraits(pid="t", sex="M", age=30, height_cm=175, n0=n0, lifts_done=("bench",), sets_per_ex=3, accessories=(),
                                     sleep_mean_h=7, bedtime_h=23, caffeine_mg=0, caffeine_times_h=(), carb_share=.5, protein_share=.2,
                                     fat_share=.3, z_reps={}, p_exec=pex, meal_n=3, n_plan_mean=n0 / pex,
                                     plan_shortfall=max(0.0, n0 - 7 * pex))
                crn = bv.CRN(3, n0)
                ex = [len(bv.base_plan(tr, w, crn, bp).train_days) * pex for w in range(2000)]
                if n0 / pex <= 7:
                    self.assertAlmostEqual(np.mean(ex), n0, delta=0.1, msg=(n0, pex))
                else:
                    self.assertAlmostEqual(np.mean(ex), 7 * pex, delta=0.1)
                    self.assertGreater(tr.plan_shortfall, 0)


# ---------------------------------------------------------------- F4 parser (absolute targets)
class F4Parser(unittest.TestCase):
    def test_kernel_uses_absolute_load(self):
        import guidance_parser as gp
        it = dict(item_id="g1", guidance_type="next_session", status="ok", title="", summary="",
                  exercises=[dict(exercise="barbell_bench_press", recommended_option="r",
                                  options=[dict(key="r", weight_kg=70.0, reps=8, reps_max=None, sets=3, rest_seconds=120)])])
        plan = bv.WeekPlan(train_days=[0], sets={"barbell_bench_press": 3}, reps_target={"barbell_bench_press": 8}, rest_s={"barbell_bench_press": 120})
        ref = dict(last_set={"barbell_bench_press": dict(weight_kg=60.0)}, as_of="2027-01-04T00:00:00")
        out, log = gp.parse_items([it], plan, ref, 1)
        self.assertEqual([o["target_var"] for o in out], ["load_abs_ex:barbell_bench_press"])
        self.assertEqual((out[0]["value"], out[0]["unit"], out[0]["reference"], out[0]["valid_days"]), (70.0, "kg", 60.0, 7))
        p = bv.apply_guidance(plan, out, [dict(J=0.5, start_weekday=0)], None, bv.CRN(1, 1), 1, 80)
        self.assertEqual(p.load_abs["barbell_bench_press"], (0.5, 70.0))


class F4cRegression(unittest.TestCase):
    @unittest.skipUnless((ROOT / "results" / "p5_001b_live" / "live" / "report.json").exists(), "stored live items are local only")
    def test_stored_items_coverage(self):
        import p5_002_parser_regression as reg
        res = reg.run()
        self.assertEqual(res["n_items"], 21)
        self.assertEqual(sum(res["coverage"].values()), 21)
        self.assertEqual(res["llm_calls"], 0)
        self.assertTrue(set(res["coverage"]) <= {"mapped", "partial", "keep", "unmapped_qualitative", "unmapped_categorical",
                                                 "recording", "invalid", "conflict", "no_counterpart"})


# ---------------------------------------------------------------- F5 k_M calibration on total dSMM
class F5SMM(unittest.TestCase):
    def test_total_dSMM_matches_benito(self):
        import p3_005_calibration as cal
        km = json.load(open(ROOT / "calibration" / "p3_005_kM.json"))
        for tau in ("8", "26", "52"):
            self.assertAlmostEqual(cal.delta_M(float(tau), km["k_M_by_tau"][tau]), 1.11, delta=0.005)
        self.assertLess(cal.delta_M(26.0, s3.k_M_from_target(26.0)), 1.11 - 0.2)    # legacy integral-H calibration falls short
        self.assertAlmostEqual(pe.k_M_for(pe.PhysioConfig(tau_M=26.0)), km["k_M_by_tau"]["26"])


# ---------------------------------------------------------------- F6 loads
class F6Loads(unittest.TestCase):
    def test_a_first_load_independent_of_latent(self):
        P, _, bp, cfg = person(i=1)
        r1 = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=7, keep_events=True)
        P2 = dict(P, x0=P["x0"].copy())
        P2["x0"][s3.I_S] = P["x0"][s3.I_S] * 1.4
        r2 = pe.simulate_world(P2, 1, "A", bp, cfg, 1, days=7, keep_events=True)
        def first(r):
            out = {}
            for s in evrows(r, "WorkoutSet"):
                out.setdefault(s["exercise"], s["weight_kg"])     # first working set ever of each exercise
            return out
        f1, f2 = first(r1), first(r2)
        self.assertTrue(f1)
        self.assertEqual(f1, f2)

    def test_b_progression_fires(self):
        P, _, _, cfg = person(i=1)
        bp = bv.params_for("null")
        r = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=84, keep_events=True)
        direct = [s for s in evrows(r, "WorkoutSet") if bv.ALL_EXERCISES[s["exercise"]]["role"] == "direct"]
        self.assertTrue(direct)
        ex = direct[0]["exercise"]
        w = [s["weight_kg"] for s in direct if s["exercise"] == ex]
        self.assertGreater(max(w[-5:]), w[0])

    def test_c_bodyweight_plates_time(self):
        self.assertEqual(se.round_plate(0.0), 0.0)
        P, _, bp, cfg = person(i=1)
        plan = bv.WeekPlan(train_days=[0], sets={"push_up": 2})
        w, why = pe._next_load(None, "push_up", bv.ALL_EXERCISES["push_up"], plan, P["traits"], bp, 80.0)
        self.assertIsNone(w)
        r = pe.simulate_world(P, 1, "A", bp, cfg, 1, days=14, keep_events=True)
        sess = evrows(r, "WorkoutSession")
        self.assertTrue(sess and all(s["ended_at"] is not None for s in sess))
        sets = evrows(r, "WorkoutSet")
        from datetime import datetime
        t = [datetime.fromisoformat(s["performed_at"]) for s in sets]
        gaps = [(b - a).total_seconds() / 60 for a, b, s in zip(t, t[1:], sets[1:]) if b.date() == a.date()]
        self.assertTrue(all(g >= pp.set_minutes(s["rest_seconds"]) - 1e-6 for g, s in zip(gaps, sets[1:])))


# ---------------------------------------------------------------- F7 sleep / caffeine
class F7Sleep(unittest.TestCase):
    def test_a_no_double_baseline(self):
        pop, *_ = demo()
        idx = next(i for i in range(len(pop)) if (pop.iloc[i].get("caf_day_total_mg") or 0) > 0)
        bp = bv.params_for("null", sleep_ar_sd_h=0.0, psi_A=0.0)     # no plan change (pi_A off)
        P, info, _, cfg = person(i=idx, bp=bp)
        r = pe.simulate_world(P, idx, "A", bp, cfg, 1, days=364, keep_events=True)
        sl = [s["total_sleep_min"] / 60 for s in evrows(r, "SleepRecord")]
        self.assertAlmostEqual(np.mean(sl), P["traits"].sleep_mean_h, delta=0.05)

    def test_b_gardiner_points(self):
        for h, v in zip(pp.GARDINER_H, pp.GARDINER_400):
            self.assertAlmostEqual(pp.f_caffeine_min(400.0, float(h)), float(v))
        self.assertEqual(pp.f_caffeine_min(0.0, 6.0), 0.0)


# ---------------------------------------------------------------- F8 guard / provenance
class F8Guard(unittest.TestCase):
    def test_a_water_drop_is_not_tissue_loss(self):
        n = 60
        F = np.full(n, 15.0)
        L = np.full(n, 55.0)
        ECF = np.full(n, 16.0)
        ECF[30:] = 14.4                  # 1.6 kg water loss in a day, ~2 % of W; 10 % of ECF
        W = F + L + ECF
        g = check_trajectory_v2(F, L, W, ECF, True, 1.75)
        self.assertNotIn("tissue_weekly_loss_fast", g["all"])
        self.assertFalse(g["legacy_W"]["valid"])

    def test_b_provenance_rows(self):
        P, _, bp, cfg = person()
        r = pe.simulate_world(P, 1, "B", bp, cfg, 1, days=21, keep_events=True, run_meta=dict(run_id="x|1", scenario_id="x"))
        need = ("run_id", "scenario_id", "pid", "world", "analytics_source", "guidance_source", "schema_version")
        for rows in (r["event_rows"], r["weekly"], r["decisions"]):
            self.assertTrue(rows)
            self.assertTrue(all(all(k in row and row[k] is not None for k in need) for row in rows))
        import inspect
        self.assertTrue(inspect.signature(pe.run_pilot).parameters["keep_events"].default)
        src = (ROOT / "src" / "run_pilot_grid.py").read_text(encoding="utf-8")
        self.assertNotIn('keep_events=(tag ==', src)


class F9Profile(unittest.TestCase):
    def test_experience_years_none(self):
        src = (ROOT / "src" / "fitgraph_live_pilot.py").read_text(encoding="utf-8")
        self.assertIn("experience_years=None", src)
        self.assertNotIn("experience_years=2", src)


# ---------------------------------------------------------------- parameters
class Params(unittest.TestCase):
    def test_p2_pal_and_energy_balance(self):
        from scipy.special import ndtri
        u = (np.arange(20000) + 0.5) / 20000
        for sex, (m, sd) in pp.PAL_DLW.items():
            x = np.array([pp.pal_total(sex, float(ndtri(v))) for v in u])
            self.assertAlmostEqual(x.mean(), m, delta=0.005)
            self.assertAlmostEqual(x.std(), sd, delta=0.01)
        P, info, _, _ = person()
        m = P["model"]
        x = P["x0"].copy()
        W0 = s3.body_weight(*x[:4])
        E_ref = info["E_ex_ref_kJ"]
        for day in range(364):
            u_ = dict(EI=m.base.EI_b, CI=m.base.CI_b, E_ex=E_ref, g=np.zeros(3), gM=0.0, d=np.zeros(3), delta=P["delta_base"])
            x, _ = s3.step_day(m, x, u_, day)
        self.assertLess(abs(s3.body_weight(*x[:4]) - W0), 0.1)
        self.assertGreater(info["pal_total"], info["pal_base_hall_eff"])

    def test_p3_decay(self):
        D = 2 * (21 - pp.DECAY_GAP_DAYS)
        self.assertAlmostEqual(math.exp(-pp.DECAY_LAMBDA * D), 0.98 * 0.967, places=12)

    def test_p4_sleep_ar(self):
        rng = np.random.default_rng(5)
        n = 200000
        rho, sd = pp.SLEEP_RHO, pp.SLEEP_SD_H
        e = rng.standard_normal(n) * sd * math.sqrt(1 - rho ** 2)
        a = np.empty(n)
        a[0] = sd * rng.standard_normal()
        for t in range(1, n):
            a[t] = rho * a[t - 1] + e[t]
        isd, rmssd = a.std() * 60, math.sqrt(np.mean(np.diff(a) ** 2)) * 60
        self.assertAlmostEqual(isd / pp.SLEEP_ISD_MIN, 1, delta=0.03)
        self.assertAlmostEqual(rmssd / pp.SLEEP_RMSSD_MIN, 1, delta=0.03)

    def test_p5_exec_beta(self):
        k = pp.P_EXEC_KAPPA
        self.assertAlmostEqual(math.sqrt(0.879 * 0.121 / (k + 1)), 0.143, places=9)       # Gohir SD reproduced
        crn = bv.CRN(9, 0)
        a = pp.P_EXEC_MEAN * k
        x = np.array([crn.beta(a, k - a, "t", i) for i in range(4000)])
        self.assertAlmostEqual(x.mean(), pp.P_EXEC_MEAN, delta=0.01)
        self.assertAlmostEqual(x.std(), math.sqrt(pp.P_EXEC_MEAN * (1 - pp.P_EXEC_MEAN) / (k + 1)), delta=0.01)
        self.assertAlmostEqual(pp.P_EXEC_MEAN, np.mean(list(pp.ADHERENCE_STUDIES.values())) / 100)

    def test_p6_bia(self):
        sd = pe.bia_sd(pe.PhysioConfig())
        self.assertAlmostEqual(sd["W"], 0.7)
        self.assertAlmostEqual(sd["FM"], math.hypot(0.5, 0.2))
        self.assertAlmostEqual(sd["SMM"], math.hypot(0.3, 0.1))


if __name__ == "__main__":
    unittest.main()
