"""R6-C final: adherence category boundaries are compared with a floating-point tolerance (m04_guidance.A_TOL)."""
import os
import sys
import unittest
from datetime import datetime
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fgm import m04_guidance as m04  # noqa: E402

ITEM = dict(item_id="w1-protein", target_var="protein_g_per_kg", direction="increase", magnitude=1.6, valid_days=7)
DEC = dict(D="accept", J=1.0, plan_changed=True)


def ev(y_pre, y):
    vals = iter((y_pre, y))
    with mock.patch.object(m04, "_observed", lambda *a, **k: next(vals)):
        return m04.evaluate_item(ITEM, DEC, None, datetime(2026, 1, 5), 70.0)


class AdherenceBoundary(unittest.TestCase):
    def test_target_up_to_rounding_is_reached(self):
        self.assertEqual(ev(0.8193952033368092, 1.5999999999999999)["category"], "reached")
        self.assertEqual(ev(0.8193952033368092, 1.6)["category"], "reached")

    def test_clearly_below_target_is_partial_and_no_change_is_none(self):
        self.assertEqual(ev(0.8, 1.59)["category"], "partial")
        self.assertEqual(ev(0.8, 0.8 + 1e-13)["category"], "none")
        r = ev(0.8, 0.8)
        self.assertEqual(r["category"], "none")
        self.assertTrue(r["accepted_not_done"])

    def test_adherence_value_itself_unchanged(self):
        r = ev(0.8, 1.2)
        self.assertAlmostEqual(r["adherence"], 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
