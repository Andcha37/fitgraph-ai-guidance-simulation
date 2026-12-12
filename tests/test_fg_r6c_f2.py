"""R6-C F2: caffeine 'time_unknown' event hours redrawn from the valid bins on an own stream (caffeine_v2.caffeine_day)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import caffeine_v2 as c2  # noqa: E402


def params(p_unknown=0.3, valid=None):
    valid = valid if valid is not None else {"06-09": 0.2, "09-12": 0.3, "12-15": 0.2}
    return {"p_consumer": {"1|18-29": 1.0, "2|18-29": 1.0},
            "amount_model": {"1": {"family": "gamma", "shape": 2.0, "scale": 50.0}, "2": {"family": "gamma", "shape": 2.0, "scale": 50.0}},
            "events": {"n_events_p": {"1": 0.2, "2": 0.4, "3+": 0.4}, "event_hour_bin_p": {**valid, "time_unknown": p_unknown},
                       "mean_ordered_share": {"1": [1.0], "2": [0.6, 0.4], "3": [0.5, 0.3, 0.2]}}}


def run(cp, n, seed=1, redraw=True):
    rng = np.random.default_rng(seed)
    rt = np.random.default_rng(seed + 1000) if redraw else None
    return [c2.caffeine_day(cp, 1, 25, rng, rt) for _ in range(n)], rng


class F2Caffeine(unittest.TestCase):
    def test_keep_mode_is_earlier_behaviour(self):
        days, _ = run(params(), 200, redraw=False)
        self.assertTrue(any(e["hour"] is None for d in days for e in d["caf_events"]))

    def test_no_missing_hours_after_redraw(self):
        days, _ = run(params(), 500)
        self.assertFalse(any(e["hour"] is None for d in days for e in d["caf_events"]))
        self.assertTrue(all(d["caf_missing_reason"] is None for d in days))

    def test_main_stream_untouched(self):
        a, ra = run(params(), 300, redraw=False)
        b, rb = run(params(), 300, redraw=True)
        self.assertEqual(ra.random(), rb.random())                 # same consumption of the main stream
        for x, y in zip(a, b):
            self.assertEqual(x["caf_total_mg"], y["caf_total_mg"])
            self.assertEqual([e["mg"] for e in x["caf_events"]], [e["mg"] for e in y["caf_events"]])
            known = [e["hour"] for e in x["caf_events"] if e["hour"] is not None]
            self.assertTrue(set(known) <= {e["hour"] for e in y["caf_events"]})
            if all(e["hour"] is not None for e in x["caf_events"]):
                self.assertEqual(x, y)

    def test_redraw_follows_conditional_bin_law(self):
        cp = params(p_unknown=0.9)
        rng, rt = np.random.default_rng(3), np.random.default_rng(4)
        hs = []
        for _ in range(4000):
            b = c2.caffeine_day(cp, 1, 25, np.random.default_rng(rng.integers(1 << 30)), rt)
            hs += [e["hour"] for e in b["caf_events"]]
        hs = np.array(hs)
        share = [np.mean((hs >= lo) & (hs < hi)) for lo, hi in ((6, 9), (9, 12), (12, 15))]
        np.testing.assert_allclose(share, [0.2 / 0.7, 0.3 / 0.7, 0.2 / 0.7], atol=0.02)

    def test_hours_sorted_and_shares_kept(self):
        days, _ = run(params(), 300)
        for d in days:
            h = [e["hour"] for e in d["caf_events"]]
            self.assertEqual(h, sorted(h))
            self.assertAlmostEqual(sum(e["mg"] for e in d["caf_events"]), d["caf_total_mg"], places=9)

    def test_zero_valid_mass_is_recorded_failure(self):
        cp = params(p_unknown=1.0, valid={"06-09": 0.0})
        days, _ = run(cp, 20)
        self.assertTrue(all(d["caf_missing_reason"] == "caffeine_valid_hour_mass_zero" for d in days))
        self.assertTrue(all(e["hour"] is None for d in days for e in d["caf_events"]))


if __name__ == "__main__":
    unittest.main()
