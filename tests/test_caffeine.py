"""Synthetic tests for the caffeine pipeline. The food codes and contents are invented
for testing. They are not real KNHANES or MFDS values."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fitgraph_knhanes_caffeine as cf  # noqa: E402

CONTENT = pd.DataFrame({
    "food_code": ["90001", "90002", "90003", "90004"],
    "caffeine_mg_per_100g": [40.0, 10.0, 0.0, np.nan],
    "status": ["measured", "category", "zero_confirmed", "unknown"],
    "source": ["test", "test", "test", "test"]}).set_index("food_code")


def frames(n=400, seed=0):
    rng = np.random.default_rng(seed)
    P = pd.DataFrame({"ID": [f"P{i:05d}" for i in range(n)], "age": rng.integers(18, 65, n),
                      "sex": rng.choice([1, 2], n), "BE5_1": rng.choice([2, 3, 4, 5, 6], n),
                      "wt_tot": rng.uniform(100, 1000, n), "HE_wt": rng.normal(68, 10, n),
                      "psu": [f"{i % 50:04d}" for i in range(n)]})
    rows = []
    for i in range(n):
        pid = f"P{i:05d}"
        rows.append({"ID": pid, "N_FCODE": "01002", "NF_INTK": 200.0, "N_MEAL_T": "0800", "N_KINDG1": "01"})
        if i % 2 == 0:
            rows.append({"ID": pid, "N_FCODE": "90001", "NF_INTK": 250.0, "N_MEAL_T": "0930", "N_KINDG1": "21"})
        if i % 5 == 0:
            rows.append({"ID": pid, "N_FCODE": "90004", "NF_INTK": 100.0, "N_MEAL_T": "8882", "N_KINDG1": "21"})
    return P, pd.DataFrame(rows)


class CaffeineTests(unittest.TestCase):
    def test_person_total_and_unknown_not_zeroed(self):
        P, rc = frames()
        pc = cf.person_caffeine(rc, CONTENT, ["01"])
        self.assertAlmostEqual(pc.loc["P00000", "caf_mg"], 100.0)            # 250 g * 40/100
        self.assertEqual(pc.loc["P00000", "status_person"], "lower_bound")   # has an unknown-content item
        self.assertEqual(pc.loc["P00001", "caf_mg"], 0.0)
        self.assertEqual(pc.loc["P00001", "status_person"], "complete")      # rice is in an assumed-free group
        self.assertEqual(pc.loc["P00000", "first_caf_hour"], 9)

    def test_unreviewed_foods_flagged_without_free_groups(self):
        P, rc = frames()
        pc = cf.person_caffeine(rc, CONTENT, [])
        self.assertEqual(pc.loc["P00001", "status_person"], "incomplete")
        self.assertGreater(pc.loc["P00001", "g_not_reviewed"], 0)

    def test_run_aggregates_and_consumer_share(self):
        P, rc = frames(1200)
        res = cf.run({"2022": P}, {"2022": rc}, CONTENT, ["01"], min_cell=30)
        ov = res["overall"]
        exp = P.loc[P.index % 2 == 0, "wt_tot"].sum() / P.wt_tot.sum()
        self.assertAlmostEqual(ov["p_consumer"], exp, places=8)
        self.assertAlmostEqual(ov["consumer"]["quantiles_mg"]["p50"], 100.0, places=6)
        self.assertNotIn("P00000", str(res))

    def test_content_validation(self):
        bad = CONTENT.reset_index().copy()
        bad.loc[0, "caffeine_mg_per_100g"] = np.nan
        p = ROOT / "tests" / "_tmp_content.csv"
        bad.to_csv(p, index=False)
        try:
            with self.assertRaises(SystemExit):
                cf.load_content(p)
        finally:
            p.unlink()


if __name__ == "__main__":
    unittest.main()
