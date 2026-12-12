"""FG-P5-001b / FG-P5-002 (parser v2, absolute targets): FitGraph Guidance parser -> behaviour kernel K (synthetic items only)."""
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import behaviour_v2 as bv  # noqa: E402
import guidance_parser as gp  # noqa: E402


def plan():
    return bv.WeekPlan(train_days=[0, 2, 4], sets={"barbell_bench_press": 3, "barbell_back_squat": 3, "leg_press": 2})


REF = dict(last_set={"barbell_bench_press": dict(weight_kg=60.0, reps=8, rest_seconds=120),
                     "barbell_back_squat": dict(weight_kg=80.0, reps=8, rest_seconds=120)},
           sleep_h=6.0, caffeine_mg_day=300.0, kcal_day=2400.0, latest_caffeine_h=17.0)


def session_item(exs):
    return dict(item_id="g1", type="next_session_plan", guidance_type="next_session", status="ok", title="다음 세션",
                summary="", exercises=[dict(exercise=e, recommended_option="recommended",
                                            options=[dict(key="recommended", **o)]) for e, o in exs])


def text_item(gtype, text, iid="g2"):
    return dict(item_id=iid, type=gtype, guidance_type=gtype, status="ok", title="", summary=text)


class SessionPlan(unittest.TestCase):
    def test_sets_load_reps_rest_new_and_unmapped(self):
        it = session_item([
            ("barbell_bench_press", dict(weight_kg=62.5, reps=5, reps_max=None, sets=4, rest_seconds=180)),
            ("back_squat", dict(weight_kg=72.5, reps=8, reps_max=None, sets=2, rest_seconds=120)),
            ("barbell_row", dict(weight_kg=40, reps=10, reps_max=12, sets=3, rest_seconds=90)),
            ("unknown_machine", dict(weight_kg=10, reps=10, reps_max=None, sets=3, rest_seconds=60)),
        ])
        out, log = gp.parse_items([it], plan(), REF, 1)
        tv = {o["target_var"]: o for o in out}
        self.assertEqual((tv["sets_ex:barbell_bench_press"]["value"], tv["sets_ex:barbell_bench_press"]["reference"]), (4, 3))
        self.assertEqual(tv["sets_ex:barbell_bench_press"]["direction"], "increase")
        b = tv["load_abs_ex:barbell_bench_press"]
        self.assertEqual((b["value"], b["unit"], b["reference"]), (62.5, "kg", 60.0))      # C-F4a: absolute kg, not a ratio
        self.assertEqual(tv["reps_ex:barbell_bench_press"]["value"], 5)
        self.assertEqual(tv["rest_ex:barbell_bench_press"]["value"], 180)
        self.assertEqual(tv["sets_ex:barbell_back_squat"]["direction"], "decrease")
        self.assertEqual(tv["load_abs_ex:barbell_back_squat"]["direction"], "decrease")
        add = tv["add_ex:barbell_row"]
        self.assertEqual(add["value"], 3)
        self.assertEqual(add["constraints"]["spec"], dict(load_kg=40.0, reps=11.0, rest_s=90.0))   # C-F4a: nothing lost
        for o in out:
            for k in ("value", "unit", "reference_time", "valid_days", "constraints", "parser_version"):
                self.assertIn(k, o)
        row = [l for l in log if l["source_item_id"] == "g1"][0]
        self.assertEqual(row["reason"], "partial")
        self.assertTrue(any("no_counterpart: unknown_machine" in f for f in row["fields"]))

    def test_same_as_plan_is_keep(self):
        it = session_item([("barbell_bench_press", dict(weight_kg=60.0, reps=8, reps_max=None, sets=3, rest_seconds=120))])
        out, log = gp.parse_items([it], plan(), REF, 1)
        self.assertEqual(out, [])
        self.assertEqual(log[0]["reason"], "keep")

    def test_load_without_history_is_absolute(self):
        it = session_item([("leg_press", dict(weight_kg=100, reps=10, reps_max=None, sets=2, rest_seconds=120))])
        out, log = gp.parse_items([it], plan(), REF, 1)
        lo = [o for o in out if o["target_var"] == "load_abs_ex:leg_press"]
        self.assertEqual(len(lo), 1)
        self.assertEqual((lo[0]["value"], lo[0]["reference"]), (100.0, None))
        self.assertEqual(lo[0]["constraints"]["reference"], "no recorded load")


class TextItems(unittest.TestCase):
    def test_frequency_both_directions(self):
        out, _ = gp.parse_items([text_item("frequency", "주 4회 운동을 권합니다")], plan(), REF, 1)
        self.assertEqual((out[0]["target_var"], out[0]["value"], out[0]["reference"]), ("sessions_per_week", 4, 3))
        out, _ = gp.parse_items([text_item("frequency", "주 2회로 줄이세요")], plan(), REF, 1)
        self.assertEqual((out[0]["direction"], out[0]["value"]), ("decrease", 2))

    def test_frequency_range_moves_to_nearest_bound(self):
        out, log = gp.parse_items([text_item("frequency", "주 3~4회")], plan(), REF, 1)
        self.assertEqual(out, [])
        self.assertEqual(log[0]["reason"], "keep")
        out, _ = gp.parse_items([text_item("frequency", "주 4-5회")], plan(), REF, 1)
        self.assertEqual(out[0]["value"], 4)

    def test_rest_day_is_not_a_session_count(self):
        out, log = gp.parse_items([text_item("rest_recovery", "주 1회 휴식일을 두세요")], plan(), REF, 1)
        self.assertEqual(out, [])
        self.assertEqual(log[-1]["mapped"], 0)

    def test_lifestyle(self):
        t = "수면을 7.5시간 이상 확보하고, 카페인은 오후 2시 이후 피하고 하루 200 mg 이하로, 단백질 1.6 g/kg"
        out, _ = gp.parse_items([text_item("lifestyle", t)], plan(), REF, 1)
        tv = {o["target_var"]: o for o in out}
        self.assertEqual(tv["bedtime"]["direction"], "increase")
        self.assertAlmostEqual(tv["bedtime"]["value"], 90)
        self.assertEqual(tv["bedtime"]["constraints"]["target_sleep_h"], 7.5)
        self.assertEqual(tv["caffeine_latest_h"]["value"], 14.0)
        self.assertAlmostEqual(tv["caffeine_rel"]["value"], -1 / 3)
        self.assertEqual(tv["caffeine_rel"]["constraints"]["target_mg_day"], 200.0)
        self.assertEqual(tv["caffeine_rel"]["direction"], "decrease")
        self.assertEqual(tv["protein_g_per_kg"]["value"], 1.6)

    def test_bounds(self):
        out, log = gp.parse_items([text_item("lifestyle", "카페인은 하루 400 mg 이하")], plan(), REF, 1)
        self.assertEqual(out, [])                                      # 300 mg already under the upper bound
        self.assertEqual(log[0]["reason"], "keep")
        out, _ = gp.parse_items([text_item("lifestyle", "수면 5시간 이상")], plan(), REF, 1)
        self.assertEqual(out, [])                                      # 6 h already above the lower bound
        out, _ = gp.parse_items([text_item("lifestyle", "수면 7-8시간")], plan(), REF, 1)
        self.assertEqual(out[0]["constraints"]["target_sleep_h"], 7.0)

    def test_qualitative_not_numbered(self):
        out, log = gp.parse_items([text_item("lifestyle", "규칙적인 수면 시간을 확보하고 카페인 시간을 조절하세요. 단백질을 챙기세요.")], plan(), REF, 1)
        self.assertEqual(out, [])                                      # C-F4d: no invented number
        self.assertIn(log[0]["reason"], ("unmapped_categorical", "unmapped_qualitative"))

    def test_conflict_session_plan_wins(self):
        sess = session_item([("barbell_bench_press", dict(weight_kg=60.0, reps=8, reps_max=None, sets=5, rest_seconds=120))])
        vol = dict(item_id="g3", guidance_type="volume", status="ok", title="", summary="",
                   exercises=[dict(exercise="barbell_bench_press", recommended_option="r",
                                   options=[dict(key="r", weight_kg=None, reps=None, reps_max=None, sets=2, rest_seconds=None)])])
        out, log = gp.parse_items([vol, sess], plan(), REF, 1)
        s = [o for o in out if o["target_var"] == "sets_ex:barbell_bench_press"]
        self.assertEqual((len(s), s[0]["value"], s[0]["source_item_id"]), (1, 5, "g1"))
        self.assertEqual({l["source_item_id"]: l["reason"] for l in log}["g3"], "conflict")

    def test_invalid_item(self):
        it = text_item("frequency", "주 4회")
        it["status"] = "error"
        out, log = gp.parse_items([it], plan(), REF, 1)
        self.assertEqual((out, log[0]["reason"]), ([], "invalid"))

    def test_recording_not_mapped(self):
        out, log = gp.parse_items([text_item("recording", "세트마다 RIR을 기록하세요")], plan(), REF, 1)
        self.assertEqual(out, [])
        self.assertIn("recording", log[-1]["reason"])


class KernelApplication(unittest.TestCase):
    def test_parsed_targets_reach_the_plan(self):
        it = session_item([("barbell_bench_press", dict(weight_kg=66.0, reps=5, reps_max=None, sets=5, rest_seconds=180)),
                           ("barbell_row", dict(weight_kg=40, reps=10, reps_max=None, sets=3, rest_seconds=90))])
        out, _ = gp.parse_items([it, text_item("frequency", "주 4회")], plan(), REF, 1)
        tr = bv.PersonTraits(pid="t", sex="M", age=30, height_cm=175, n0=3, lifts_done=("bench", "squat"), sets_per_ex=3,
                             accessories=("leg_press",), sleep_mean_h=7, bedtime_h=23.5, caffeine_mg=0, caffeine_times_h=(),
                             carb_share=.55, protein_share=.15, fat_share=.3, z_reps={l: 0.0 for l in bv.LIFTS}, p_exec=.9, meal_n=3)
        crn = bv.CRN(1, 1)
        p1 = bv.apply_guidance(plan(), out, [dict(J=1.0, start_weekday=0)] * len(out), tr, crn, 1, 80)
        self.assertEqual(p1.sets["barbell_bench_press"], 5)
        self.assertEqual(p1.load_abs["barbell_bench_press"], (1.0, 66.0))
        self.assertEqual(p1.reps_target["barbell_bench_press"], 5)
        self.assertEqual(p1.rest_s["barbell_bench_press"], 180)
        self.assertEqual(p1.sets["barbell_row"], 3)
        self.assertEqual(len(p1.train_days), 4)
        p0 = bv.apply_guidance(plan(), out, [dict(J=0.0, start_weekday=0)] * len(out), tr, crn, 1, 80)
        self.assertEqual((p0.sets, p0.load_rel, p0.load_abs, p0.reps_target, p0.rest_s, p0.train_days), (plan().sets, {}, {}, {}, {}, [0, 2, 4]))

    def test_observed_reference_has_no_future(self):
        st = bv.ObservedStore()
        t = datetime(2027, 1, 11)
        st.add("WorkoutSet", dict(performed_at=datetime(2027, 1, 8, 18), exercise="barbell_bench_press", weight_kg=60.0, reps=8,
                                  set_type="working", rest_seconds=120))
        st.add("WorkoutSet", dict(performed_at=datetime(2027, 1, 12, 18), exercise="barbell_bench_press", weight_kg=99.0, reps=8,
                                  set_type="working", rest_seconds=120))
        ref = gp.observed_reference(st, t)
        self.assertEqual(ref["last_set"]["barbell_bench_press"]["weight_kg"], 60.0)


if __name__ == "__main__":
    unittest.main()
