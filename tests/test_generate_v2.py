"""Integration tests for generate_population_v2 on the synthetic fixture."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate_population_v2 as g2  # noqa: E402


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.sp, cls.cp = g2.demo_params()
        cls.full, cls.prov = g2.generate_population_v2(cls.p, cls.sp, cls.cp, None, 400, 11)

    def test_modules_do_not_change_base_population(self):
        base, _ = g2.generate_population_v2(self.p, None, None, None, 400, 11)
        pd.testing.assert_frame_equal(base[g2.BASE_COLS], self.full[g2.BASE_COLS])

    def test_module_streams_independent(self):
        cp2 = json.loads(json.dumps(self.cp))
        cp2["amount_model"]["1"]["mu"] = 5.5
        other, _ = g2.generate_population_v2(self.p, self.sp, cp2, None, 400, 11)
        cols = [c for c in self.full if c.startswith("latent_e1rm")]
        pd.testing.assert_frame_equal(other[cols], self.full[cols])

    def test_reproducible_and_schema(self):
        again, _ = g2.generate_population_v2(self.p, self.sp, self.cp, None, 400, 11)
        pd.testing.assert_frame_equal(again, self.full)
        for c in g2.BASE_COLS + ["latent_e1rm_bench_kg", "observed_e1rm_bench_kg", "exercise_participation_bench",
                                 "caf_day_status", "caf_day_total_mg", "SMM_kg", "SMM_pct", "smm_missing_reason", "nutrition_scope"]:
            self.assertIn(c, self.full.columns)
        self.assertTrue(self.full.pid.is_unique)
        self.assertTrue(self.full.SMM_kg.isna().all())                       # blocked, never FFM/ALM
        self.assertTrue(self.full.smm_missing_reason.str.startswith("blocked").all())
        self.assertEqual(self.prov["modules"]["smm"]["status"], "BLOCKED")
        pos = self.full[self.full.caf_day_status == "positive"]
        for _, r in pos.iterrows():
            self.assertAlmostEqual(sum(e["mg"] for e in json.loads(r.caf_day_events)), r.caf_day_total_mg, places=6)

    def test_missing_modules_are_null_with_reason(self):
        base, prov = g2.generate_population_v2(self.p, None, None, None, 50, 3)
        self.assertTrue(base.latent_e1rm_bench_kg.isna().all())
        self.assertTrue((base.caf_day_status == "unknown").all())
        self.assertEqual(prov["modules"]["caffeine"]["status"], "NOT_GENERATED")


if __name__ == "__main__":
    unittest.main()
