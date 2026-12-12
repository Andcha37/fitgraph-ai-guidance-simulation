"""FG-RESET-001-R7 PRELAUNCH: request / response contract between the simulator and the chat-session reasoner.

Pure tests (no FitGraph import): identity / freshness / single use, schema, the M03 mapping (values from the service,
acting only when shown), the analytics research rules and the agreement of natural language, parser and structured
targets. The service-side path (DB, tools, checks) is validated by src/fg_r7_offline.py.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import fg_r7_contract as C  # noqa: E402
import fg_r7_stats as S  # noqa: E402

REQ = dict(request_id="rq-abc", input_hash="h" * 64, phase="analytics", week=3, evidence_cutoff="2027-01-25T00:00:00+09:00")


def env(**kw):
    return dict(dict(request_id="rq-abc", input_hash="h" * 64, phase="analytics", week=3,
                     evidence_cutoff="2027-01-25T00:00:00+09:00"), **kw)


class Envelope(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(C.envelope_errors(env(), REQ, set()), [])

    def test_foreign_stale_wrong_week_phase_duplicate(self):
        self.assertTrue(C.envelope_errors(env(request_id="rq-x"), REQ, set()))
        self.assertTrue(C.envelope_errors(env(input_hash="0" * 64), REQ, set()))
        self.assertTrue(C.envelope_errors(env(week=4), REQ, set()))
        self.assertTrue(C.envelope_errors(env(phase="guidance"), REQ, set()))
        self.assertTrue(C.envelope_errors(env(evidence_cutoff="2027-02-01T00:00:00+09:00"), REQ, set()))
        self.assertTrue(any("already" in e for e in C.envelope_errors(env(), REQ, {"rq-abc"})))
        self.assertEqual(C.envelope_errors(None, REQ, set()), ["missing 'research' block"])

    def test_request_id_is_opaque_and_stable(self):
        a = C.request_id("run", "L1", 0, 3, "analytics")
        self.assertEqual(a, C.request_id("run", "L1", 0, 3, "analytics"))
        self.assertNotEqual(a, C.request_id("run", "L2", 0, 3, "analytics"))
        self.assertNotIn("L1", a)


class Schema(unittest.TestCase):
    def test_research_schema(self):
        ok = env(self_monitoring=dict(sessions_per_week_4wk=3.0, sleep_mean_h_7d=None, evidence=["a1"]))
        self.assertEqual(C.schema_errors(ok, C.RESEARCH_SCHEMA_ANALYTICS), [])
        bad = env(self_monitoring=dict(sessions_per_week_4wk="3", evidence=["a1"]))
        errs = C.schema_errors(bad, C.RESEARCH_SCHEMA_ANALYTICS)
        self.assertTrue(any("sleep_mean_h_7d" in e for e in errs) and any("type" in e for e in errs))

    def test_nan_is_not_a_number(self):
        self.assertTrue(C.schema_errors(float("nan"), {"type": "number"}))

    def test_valid_days_must_be_7(self):
        t = dict(guidance_item=0, kind="sets", exercise="deadlift", direction="keep", value=3, value_max=None,
                 unit="sets/session", reference=None, valid_days=14, constraints=[], evidence=["q1"])
        errs = C.schema_errors(env(phase="guidance", targets=[t]), C.RESEARCH_SCHEMA_GUIDANCE)
        self.assertTrue(any("valid_days" in e for e in errs))


ANS = dict(status="answered", answer="최근 평균 운동 횟수는 주 3.25회, 평균 수면은 6.42시간입니다.",
           key_findings=[dict(statement="주 3.25회", evidence=["a1"]), dict(statement="S03 결과", evidence=["s1"])],
           factors=[dict(name="세션", concepts=["ExerciseSession"], relation="기록", evidence=["q1"], status="analysed")])
SNAP = dict(sessions_per_week_4wk=3.25, sleep_mean_h_7d=6.42)
IDS = {"a1", "x1", "q1", "s1"}


class AnalyticsRules(unittest.TestCase):
    def sm(self, s=3.25, h=6.42, ev=("a1",)):
        return dict(self_monitoring=dict(sessions_per_week_4wk=s, sleep_mean_h_7d=h, evidence=list(ev)))

    def test_ok(self):
        self.assertEqual(C.analytics_research_errors(ANS, self.sm(), SNAP, IDS, {}), [])

    def test_value_differs_from_a1(self):
        self.assertTrue(C.analytics_research_errors(ANS, self.sm(s=4.25), SNAP, IDS, {}))

    def test_value_not_in_text(self):
        a = dict(ANS, answer="수면 기록이 있습니다.", key_findings=[dict(statement="S03", evidence=["s1"])])
        errs = C.analytics_research_errors(a, self.sm(), SNAP, IDS, {})
        self.assertTrue(any("not stated" in e for e in errs))

    def test_only_a1_cited_is_refused(self):
        a = dict(ANS, key_findings=[dict(statement="주 3.25회", evidence=["a1"])], factors=[])
        errs = C.analytics_research_errors(a, self.sm(), SNAP, IDS, {})
        self.assertTrue(any("ontology" in e for e in errs))

    def test_null_values_are_allowed(self):
        a = dict(ANS, answer="기록을 분석했습니다.", key_findings=[dict(statement="S03", evidence=["s1"])])
        self.assertEqual(C.analytics_research_errors(a, self.sm(None, None, ()), SNAP, IDS, {}), [])


class M03Mapping(unittest.TestCase):
    PRIV = dict(status="valid", sessions_4wk_mean=3.25, sleep_mean_h=6.4166)

    def test_values_from_service_only_when_shown(self):
        I = C.insight_for_m03(True, "answered", dict(self_monitoring=dict(sessions_per_week_4wk=3.25, sleep_mean_h_7d=None)), self.PRIV)
        self.assertEqual((I["status"], I["sessions_4wk_mean"], I["sleep_mean_h"]), ("valid", 3.25, None))
        I = C.insight_for_m03(True, "answered", dict(self_monitoring=dict(sessions_per_week_4wk=3.25, sleep_mean_h_7d=6.42)), self.PRIV)
        self.assertEqual(I["sleep_mean_h"], 6.4166)          # the unrounded service value, never the LLM's copy

    def test_failed_insufficient_cannot_answer(self):
        self.assertEqual(C.insight_for_m03(False, None, None, self.PRIV)["status"], "error")
        self.assertEqual(C.insight_for_m03(True, "answered", {}, dict(status="insufficient"))["status"], "insufficient")
        self.assertEqual(C.insight_for_m03(True, "cannot_answer", {}, self.PRIV)["status"], "insufficient")


SIM_TO_FG = {"barbell_bench_press": "barbell_bench_press", "barbell_deadlift": "deadlift"}


def tgt(**kw):
    base = dict(guidance_item=0, kind="load_kg", exercise="deadlift", direction="keep", value=120.0, value_max=None, unit="kg",
                reference=dict(value=120.0, observed_at="2027-01-20", evidence="q1"), valid_days=7, constraints=[], evidence=["q1"])
    return dict(base, **kw)


G = dict(summary="s", items=[dict(type="next_session", title="다음 세션", recommendation="데드리프트 3세트 5-8회",
                                  reasons=[], evidence=["q1"], conditions=[], uncertainty=[],
                                  exercises=[dict(exercise="deadlift", sets=3, reps=5, reps_max=8, weight_kg=120.0, rest_seconds=180, note="")]),
                             dict(type="frequency", title="빈도", recommendation="주 4회 운동하세요.", reasons=[], evidence=["a1"],
                                  conditions=[], uncertainty=[], exercises=[])])
STORED = [dict(item_id="g0"), dict(item_id="g1")]
EV = {"q1": '{"rows": [{"code": "deadlift", "top_kg": 120.0}]}', "a1": '{"sessions_per_week_4wk": 3.25}'}
CUT = "2027-01-25T00:00:00+09:00"


def parsed(tv, value, src="g0", **c):
    return dict(item_id=f"w3-{src}-0", source_item_id=src, target_var=tv, value=value, constraints=c)


class GuidanceTargets(unittest.TestCase):
    def run_(self, targets, items, log=()):
        return C.guidance_target_errors(G, targets, items, list(log), STORED, {"q1", "a1"}, EV, CUT, SIM_TO_FG)

    def test_agree(self):
        ts = [tgt(), tgt(kind="sets", value=3, unit="sets/session", reference=None),
              tgt(kind="reps", value=5, value_max=8, unit="reps", reference=None),
              tgt(guidance_item=1, kind="sessions_per_week", exercise=None, value=4, unit="sessions/week", direction="increase",
                  reference=dict(value=3.25, observed_at="2027-01-24", evidence="a1"), evidence=["a1"])]
        items = [parsed("load_abs_ex:barbell_deadlift", 120.0), parsed("reps_ex:barbell_deadlift", 6.5),
                 parsed("sessions_per_week", 4, src="g1")]
        err, agreed, _ = self.run_(ts, items)
        self.assertEqual(err, [])
        self.assertEqual(len(agreed), 3)

    def test_target_differs_from_prescription(self):
        err, _, _ = self.run_([tgt(value=122.5)], [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("prescription" in e for e in err))

    def test_parser_item_without_target(self):
        err, agreed, _ = self.run_([], [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("no structured target" in e for e in err))
        self.assertEqual(agreed, [])

    def test_text_target_the_parser_cannot_read(self):
        t = tgt(guidance_item=1, kind="protein_g_per_kg", exercise=None, value=4, unit="g/kg/day", direction="increase",
                reference=None, evidence=["a1"])
        err, _, _ = self.run_([t], [], log=[dict(source_item_id="g1", reason="unmapped_qualitative", fields=[])])
        self.assertTrue(any("not read from the natural language" in e for e in err))

    def test_keep_explains_an_unread_target(self):
        t = tgt(guidance_item=1, kind="sessions_per_week", exercise=None, value=4, unit="sessions/week", direction="increase",
                reference=None, evidence=["a1"])
        err, _, diag = self.run_([t], [], log=[dict(source_item_id="g1", reason="keep", fields=["keep: sessions/week equals the current plan"])])
        self.assertEqual(err, [])
        self.assertEqual(len(diag), 1)

    def test_reference_must_be_observed_and_not_future(self):
        err, _, _ = self.run_([tgt(reference=dict(value=125.0, observed_at="2027-01-20", evidence="q1"), direction="decrease", value=120.0)],
                              [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("does not appear" in e for e in err))
        err, _, _ = self.run_([tgt(reference=dict(value=120.0, observed_at="2027-02-01", evidence="q1"))],
                              [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("cutoff" in e for e in err))

    def test_units_duplicates_and_direction(self):
        err, _, _ = self.run_([tgt(unit="lb"), tgt()], [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("unit" in e for e in err) and any("duplicate" in e for e in err))
        err, _, _ = self.run_([tgt(direction="increase")], [parsed("load_abs_ex:barbell_deadlift", 120.0)])
        self.assertTrue(any("direction" in e for e in err))

    def test_no_items_no_targets(self):
        self.assertEqual(C.guidance_target_errors(None, [], [], [], [], set(), {}, CUT, SIM_TO_FG)[0], [])
        self.assertTrue(C.guidance_target_errors(None, [tgt()], [], [], [], set(), {}, CUT, SIM_TO_FG)[0])


class Stats(unittest.TestCase):
    def test_required_n_and_mcse(self):
        self.assertIsNone(S.required_n(2.0, None))
        self.assertEqual(S.required_n(2.0, 1.0), 16)           # ceil((1.96 * 2 / 1)^2) = ceil(15.37)
        d = S.describe([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(d["mcse"], d["sd"] / 2.0)
        self.assertEqual(S.describe([])["n"], 0)

    def test_offline_label_and_no_invented_pairs(self):
        o = dict(W=80.0, FM=16.0, SMM=35.0, S_bench=80.0, S_squat=100.0, S_deadlift=120.0)
        wk = [dict(o, sessions=3)]
        person = lambda d: dict(status="completed", outcomes=dict(d0=o, w4=d, w12=d, w26=d, w52=d), weekly=wk, decisions=[],
                                item_evaluations=[], inference=[], diag={}, traits=dict(sex=1, age=30, n0=3))
        res = dict(run=dict(run_id="t", reasoner="mock"),
                   persons={"0": dict(A=person(o), B=person(dict(o, SMM=35.5))), "1": dict(A=person(o))})
        out = S.analyse(res)
        self.assertIn("NOT an LLM", out["label"])
        self.assertEqual(out["pairs_complete"], 1)
        self.assertEqual(len(out["pairs_incomplete"]), 1)
        self.assertAlmostEqual(out["outcomes"]["SMM"]["delta_B_minus_A"]["mean"], 0.5)
        self.assertIsNone(out["outcomes"]["SMM"]["required_pairs"]["N"])


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------------------ compact answer format (fixed template rendering)
def _to_items_like(g):
    """The stored item shape of app.guidance.service.to_items (what the parser reads), built without the service."""
    out = []
    for n, it in enumerate(g["items"], start=1):
        exs = [{"exercise": ex["exercise"], "recommended_option": "recommended",
                "options": [{"key": "recommended", **{k: ex[k] for k in ("weight_kg", "reps", "reps_max", "sets", "rest_seconds")}}]}
               for ex in it["exercises"]]
        out.append({"item_id": f"g{n}", "type": it["type"], "guidance_type": it["type"], "status": "ok", "title": it["title"],
                    "summary": it["recommendation"], **({"exercises": exs} if exs else {})})
    return out


def _parse(g, plan_self, ref):
    import guidance_parser as gp
    stored = _to_items_like(g)
    parsed, log = gp.parse_items(stored, plan_self, ref, 3)
    return stored, parsed, log, gp


def T(kind, value, exercise=None, value_max=None, evidence=("q1",), reference=None, **_):
    return dict(kind=kind, exercise=exercise, value=value, value_max=value_max, reference=reference, evidence=list(evidence))


class CompactAnalytics(unittest.TestCase):
    def test_schema_and_rendering(self):
        c = {"status": "answered", "findings": [{"metric": "가슴 주간 세트", "value": 12, "unit": "세트", "evidence": ["q1"]},
                                                {"metric": "S03 분석 실행", "value": None, "unit": None, "evidence": ["s1"]}],
             "self_monitoring": {"sessions_per_week_4wk": 3.25, "sleep_mean_h_7d": None}}
        self.assertEqual(C.schema_errors(c, C.COMPACT_ANALYTICS_SCHEMA), [])
        ans, sm = C.render_analytics(c)
        self.assertEqual(C.numbers_in(ans["answer"]), {"3.25"})                   # the template adds no number of its own
        self.assertEqual([f["statement"] for f in ans["key_findings"]], ["가슴 주간 세트: 12 세트", "S03 분석 실행"])
        self.assertEqual(sm, {"sessions_per_week_4wk": 3.25, "sleep_mean_h_7d": None, "evidence": ["a1"]})
        snap = {"sessions_per_week_4wk": 3.25, "sleep_mean_h_7d": 6.8}
        self.assertEqual(C.analytics_research_errors(ans, {"self_monitoring": sm}, snap, {"a1", "q1", "s1"}, {}), [])
        # a value shown only acts when shown: sleep left out -> M03 receives no sleep value
        I = C.insight_for_m03(True, "answered", {"self_monitoring": sm}, dict(status="valid", sessions_4wk_mean=3.25, sleep_mean_h=6.8))
        self.assertEqual((I["sessions_4wk_mean"], I["sleep_mean_h"]), (3.25, None))

    def test_differs_from_a1_and_only_a1(self):
        c = {"status": "answered", "findings": [{"metric": "주간 운동", "value": 3, "unit": "회", "evidence": ["a1"]}],
             "self_monitoring": {"sessions_per_week_4wk": 4.25, "sleep_mean_h_7d": None}}
        ans, sm = C.render_analytics(c)
        e = C.analytics_research_errors(ans, {"self_monitoring": sm}, {"sessions_per_week_4wk": 3.25}, {"a1"}, {})
        self.assertTrue(any("differs from a1" in x for x in e) and any("not only a1" in x for x in e))

    def test_cannot_answer_and_schema_errors(self):
        ans, sm = C.render_analytics({"status": "cannot_answer", "findings": [],
                                      "self_monitoring": {"sessions_per_week_4wk": None, "sleep_mean_h_7d": None}})
        self.assertEqual(C.numbers_in(ans["answer"]), set())
        self.assertEqual(sm["evidence"], [])
        self.assertTrue(C.schema_errors({"status": "answered", "findings": [], "self_monitoring": {}, "answer": "x"},
                                        C.COMPACT_ANALYTICS_SCHEMA))
        self.assertTrue(C.schema_errors({"status": "clarify", "findings": [],
                                         "self_monitoring": {"sessions_per_week_4wk": None, "sleep_mean_h_7d": None}},
                                        C.COMPACT_ANALYTICS_SCHEMA))


class CompactGuidance(unittest.TestCase):
    def setUp(self):
        import behaviour_v2 as bv
        self.ps = bv.WeekPlan(train_days=[0, 2, 4], sets={"barbell_bench_press": 3}, reps_target={"barbell_bench_press": 8})
        self.ref = dict(as_of="2027-01-25T00:00:00", last_set={"barbell_bench_press": {"weight_kg": 60.0, "reps": 8}},
                        sleep_h=6.5, caffeine_mg_day=200.0, latest_caffeine_h=17.0, protein_g_per_kg=1.2, weight_kg=70.0,
                        protein_g_day=84.0, kcal_day=2400.0)

    def _agree(self, compact):
        self.assertEqual(C.schema_errors(compact, C.COMPACT_GUIDANCE_SCHEMA) + C.compact_guidance_errors(compact), [])
        g, full = C.render_guidance(compact)
        stored, parsed, log, gp = _parse(g, self.ps, self.ref)
        err, agreed, _ = C.guidance_target_errors(g, full, parsed, log, stored, {"q1", "a1"}, {"q1": "", "a1": ""},
                                                  "2027-01-25T00:00:00+09:00", gp.SIM_TO_FG)
        return g, full, parsed, err, agreed

    def test_every_kind_reaches_the_parser_unchanged(self):
        c = {"targets": [T("sets", 4, "barbell_bench_press"), T("reps", 5, "barbell_bench_press", value_max=8),
                         T("load_kg", 62.5, "barbell_bench_press"), T("rest_s", 180, "barbell_bench_press"),
                         T("sessions_per_week", 4), T("sleep_h", 7.5), T("caffeine_mg_day", 100, direction="decrease"),
                         T("caffeine_latest_h", 14, direction="decrease"), T("protein_g_per_kg", 1.6),
                         T("energy_kcal_day", 2200, direction="decrease")]}
        g, full, parsed, err, agreed = self._agree(c)
        self.assertEqual(err, [])
        self.assertEqual(len(agreed), len(parsed))
        self.assertEqual(sorted(i["target_var"] for i in parsed),
                         sorted(["sets_ex:barbell_bench_press", "load_abs_ex:barbell_bench_press", "reps_ex:barbell_bench_press",
                                 "rest_ex:barbell_bench_press", "sessions_per_week", "bedtime", "caffeine_rel",
                                 "caffeine_latest_h", "protein_g_per_kg", "energy_rel"]))
        self.assertEqual(g["items"][0]["exercises"], [{"exercise": "barbell_bench_press", "sets": 4, "reps": 5, "reps_max": 8,
                                                       "weight_kg": 62.5, "rest_seconds": 180, "note": ""}])
        self.assertTrue(all(t["valid_days"] == 7 and t["unit"] == C.TARGET_KINDS[t["kind"]][0] for t in full))
        for it in g["items"][1:]:                       # text items: the only numbers are the submitted values
            self.assertFalse(it["exercises"])
        self.assertEqual(C.numbers_in(g["summary"]) | C.numbers_in(g["items"][0]["title"]), set())

    def test_energy_percent_and_ranges(self):
        g, full, parsed, err, agreed = self._agree({"targets": [T("energy_pct", -10, direction="decrease"),
                                                                T("sessions_per_week", 4, value_max=5),
                                                                T("sleep_h", 7, value_max=8)]})
        self.assertEqual(err, [])
        self.assertEqual(sorted(i["target_var"] for i in agreed), ["bedtime", "energy_rel", "sessions_per_week"])

    def test_format_rules(self):
        bad = {"targets": [T("sets", 3.5, "barbell_bench_press"), T("load_kg", 60, "barbell_bench_press", value_max=70),
                           T("sleep_h", 7, exercise="barbell_bench_press"), T("rest_s", 120)]}
        e = C.compact_guidance_errors(bad)
        self.assertTrue(any("integer" in x for x in e) and any("value_max" in x for x in e)
                        and any("not allowed" in x for x in e) and any("required" in x for x in e))
        self.assertEqual(C.render_guidance(None), (None, []))
        self.assertEqual(C.render_guidance({"targets": []}), (None, []))
        self.assertTrue(C.schema_errors({"targets": [], "items": []}, C.COMPACT_GUIDANCE_SCHEMA))


class CompactSessionsAndDirection(unittest.TestCase):
    def test_sessions_target_whole_reference_real_direction_derived(self):
        ref = {"value": 4.5, "observed_at": "2027-01-24T00:00:00", "evidence": "a1"}
        self.assertTrue(any("integer" in e for e in C.compact_guidance_errors({"targets": [T("sessions_per_week", 4.5, reference=ref)]})))
        self.assertTrue(any("integer" in e for e in C.compact_guidance_errors({"targets": [T("sessions_per_week", 4, value_max=4.5)]})))
        self.assertEqual(C.compact_guidance_errors({"targets": [T("sessions_per_week", 4, reference=ref)]}), [])
        g, full = C.render_guidance({"targets": [T("sessions_per_week", 4, reference=ref), T("sessions_per_week", 5, reference=ref),
                                                 T("sleep_h", 7, reference=dict(ref, value=7))]})
        self.assertEqual([t["direction"] for t in full], ["decrease", "increase", "keep"])
        # the research check on direction can no longer contradict, and the reference may stay real-valued
        e, _, _ = C.guidance_target_errors(g, full[:1], [], [], [{"item_id": "g1"}, {"item_id": "g2"}, {"item_id": "g3"}],
                                           {"a1"}, {"a1": "4.5"}, "2027-01-25T00:00:00+09:00", {})
        self.assertFalse(any("direction" in x for x in e))
        self.assertTrue(C.schema_errors({"targets": [dict(T("sessions_per_week", 4), direction="keep")]}, C.COMPACT_GUIDANCE_SCHEMA))

    def test_direction_without_reference(self):
        _, full = C.render_guidance({"targets": [T("energy_pct", -10), T("protein_g_per_kg", 1.6)]})
        self.assertEqual([t["direction"] for t in full], ["decrease", "increase"])
