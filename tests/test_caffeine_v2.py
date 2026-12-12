"""Synthetic tests for caffeine_v2 (no KNHANES data)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import caffeine_v2 as c2  # noqa: E402


def content():
    rows = []
    for y in ("2022", "2023"):
        for code, name, val, mt in (("15100", "커피, 원두", 40.0, "foreign_category"), ("15200", "녹차", 0.0, "zero_verified"),
                                    ("15300", "박카스", None, "unknown"), ("15400", "콜라", 10.0, "foreign_category")):
            r = {k: None for k in c2.V2_COLS}
            r.update(year=y, code=code, name=name, caffeine_mg_per_100g=val, match_type=mt, quantity_unit="g")
            rows.append(r)
    return pd.DataFrame(rows)


SCREEN = pd.DataFrame({"year": ["2022", "2023"], "code": ["01001", "01001"], "name": ["쌀", "쌀"]})


class ContentTableTests(unittest.TestCase):
    def test_valid_table_passes(self):
        self.assertEqual(c2.validate_v2(content()), [])

    def test_validation_catches_errors(self):
        t = content()
        t2 = pd.concat([t, t.iloc[[0]]])
        self.assertIn("duplicate year x code", c2.validate_v2(t2))
        t3 = t.copy(); t3.loc[0, "caffeine_mg_per_100g"] = -1
        self.assertIn("negative content", c2.validate_v2(t3))
        t4 = t.copy(); t4.loc[0, ["low", "high"]] = [50, 60]
        self.assertIn("low <= value <= high violated", c2.validate_v2(t4))
        t5 = t.copy(); t5.loc[0, "quantity_unit"] = "mL"
        self.assertIn("mL-based content without density", c2.validate_v2(t5))
        t6 = t.copy(); t6.loc[2, "caffeine_mg_per_100g"] = 5
        self.assertIn("unknown rows must have no value", c2.validate_v2(t6))
        t7 = t.copy(); t7.loc[0, "match_type"] = "guess"
        self.assertTrue(any("invalid match_type" in e for e in c2.validate_v2(t7)))

    def test_hhmm_parsing(self):
        t = c2.parse_hhmm(pd.Series([930, 2359, 2475, 1260, 8881, np.nan, 0]))
        self.assertEqual(t.time_status.tolist(), ["valid", "valid", "invalid", "invalid", "special_unknown", "missing", "valid"])
        self.assertEqual(t.hour.tolist()[:2], [9, 23])
        self.assertTrue(np.isnan(t.hour[2]) and np.isnan(t.hour[4]))


class RecordAndPersonTests(unittest.TestCase):
    def rc(self):
        return pd.DataFrame({
            "year": ["2022", "2022", "2022", "2022", "2023", "2023", "2022", "2022"],
            "ID": ["A", "A", "B", "B", "A", "A", "C", "D"],
            "N_FCODE": ["15100", "15400", "15300", "01001", "15100", "15100", "01001", "15100"],
            "NF_INTK": [200, 100, 50, 300, 100, np.nan, 100, 100],
            "N_MEAL_T": [800, 1300, 900, 900, 1000, 8881, 700, 1200]})

    def test_status_and_year_join(self):
        r = c2.record_content(self.rc(), content(), SCREEN)
        st = r.status.tolist()
        self.assertEqual(st, ["content", "content", "unknown", "name_screened", "content", "amount_missing", "name_screened", "content"])
        self.assertEqual(float(r.mg[r.status == "amount_missing"].sum()), 0.0)
        p = c2.person_day(r)
        self.assertEqual(len(p), 5)                                # (2022,A) and (2023,A) are separate person-days
        self.assertAlmostEqual(p.loc[("2022", "A"), "c_known"], 200 * 0.4 + 100 * 0.1)
        self.assertEqual(p.loc[("2022", "A"), "status"], "positive_estimated")
        self.assertEqual(p.loc[("2022", "A"), "n_events"], 2)
        self.assertEqual(p.loc[("2022", "B"), "status"], "indeterminate_zero")
        self.assertEqual(p.loc[("2023", "A"), "status"], "incomplete_positive")   # missing amount is unknown, not 0
        self.assertEqual(p.loc[("2022", "C"), "status"], "confirmed_zero")

    def test_unit_unknown_scenario(self):
        r = c2.record_content(self.rc(), content(), SCREEN, "UNIT_UNKNOWN")
        self.assertTrue((r.loc[r.code == "15100", "status"].isin(["unknown", "amount_missing"])).all())
        with self.assertRaises(ValueError):
            c2.record_content(self.rc(), content(), SCREEN, "BEANS_GUESS")

    def test_not_in_codebook_is_unknown(self):
        rc = pd.DataFrame({"year": ["2022"], "ID": ["Z"], "N_FCODE": ["99999"], "NF_INTK": [10], "N_MEAL_T": [900]})
        r = c2.record_content(rc, content(), SCREEN)
        self.assertEqual(r.status.iloc[0], "not_in_codebook")
        self.assertEqual(c2.person_day(r).status.iloc[0], "indeterminate_zero")


class DistributionTests(unittest.TestCase):
    def test_gamma_fit_and_cdf(self):
        rng = np.random.default_rng(0)
        y = rng.gamma(2.5, 40, 20000)
        m = c2.fit_gamma(y, np.ones_like(y))
        self.assertAlmostEqual(m["shape"], 2.5, delta=0.08)
        self.assertAlmostEqual(m["shape"] * m["scale"], y.mean(), delta=0.5)
        F = c2.gamma_cdf([50, 100, 300], 2.5, 40)
        emp = [(y <= v).mean() for v in (50, 100, 300)]
        np.testing.assert_allclose(F, emp, atol=0.01)

    def test_families_and_ks(self):
        rng = np.random.default_rng(1)
        y = np.exp(rng.normal(4.5, 0.9, 5000))
        w = np.ones_like(y)
        for fam in ("lognormal", "gamma", "empirical"):
            m = c2.fit_family(fam, y, w)
            q = c2.quantile(m, [.25, .5, .75])
            self.assertTrue(np.all(np.diff(q) > 0))
        self.assertLess(c2.weighted_ks(c2.fit_family("lognormal", y, w), y, w), 0.03)
        with self.assertRaises(ValueError):
            c2.fit_family("weibull", y, w)


class GeneratorTests(unittest.TestCase):
    def params(self, fam="lognormal"):
        amt = {"lognormal": {"family": "lognormal", "mu": 4.5, "sigma": 0.9},
               "gamma": {"family": "gamma", "shape": 2.0, "scale": 60.0},
               "empirical": c2.fit_family("empirical", np.exp(np.random.default_rng(2).normal(4.5, .8, 3000)), np.ones(3000))}[fam]
        return {"p_consumer": {f"{s}|{lo}-{hi}": 0.7 for s in (1, 2) for lo, hi in c2.AGE10} | {"2|50-64": "<30"},
                "amount_model": {"1": amt, "2": amt},
                "events": {"n_events_p": {"1": .5, "2": .3, "3": .15, "4+": .05},
                           "event_hour_bin_p": {"06-09": .3, "09-12": .4, "12-15": .2, "time_unknown": .1},
                           "mean_ordered_share": {"1": [1.0], "2": [.6, .4], "3": [.5, .3, .2]}}}

    def test_day_draw_conserves_total_and_valid_hours(self):
        rng = np.random.default_rng(3)
        for fam in ("lognormal", "gamma", "empirical"):
            cp = self.params(fam)
            for _ in range(300):
                d = c2.caffeine_day(cp, 1, 30, rng)
                if d["caf_status"] == "zero":
                    self.assertEqual(d["caf_total_mg"], 0.0)
                    continue
                ev = d["caf_events"]
                self.assertAlmostEqual(sum(e["mg"] for e in ev), d["caf_total_mg"], places=6)
                self.assertTrue(all(e["mg"] >= 0 for e in ev))
                self.assertTrue(all(e["hour"] is None or 0 <= e["hour"] < 24 for e in ev))

    def test_suppressed_cell_is_unknown_not_zero(self):
        d = c2.caffeine_day(self.params(), 2, 55, np.random.default_rng(0))
        self.assertEqual(d["caf_status"], "unknown")
        self.assertTrue(np.isnan(d["caf_total_mg"]))


if __name__ == "__main__":
    unittest.main()


class EndToEndTests(unittest.TestCase):
    def test_run_on_synthetic_three_years(self):
        rng = np.random.default_rng(7)
        P, R = [], []
        for y in c2.YEARS:
            n = 600
            ids = [f"{y}_{i}" for i in range(n)]
            P.append(pd.DataFrame({"year": y, "ID": ids, "age": rng.integers(18, 65, n), "sex": rng.choice([1, 2], n),
                                   "BE5_1": rng.choice([2, 3, 4, 5, 6], n), "wt_tot": rng.uniform(500, 1500, n),
                                   "HE_wt": rng.normal(68, 12, n), "psu": rng.integers(1, 50, n).astype(str)}))
            for i in ids:
                R.append({"year": y, "ID": i, "N_FCODE": "01001", "NF_INTK": 200, "N_MEAL_T": 1200})
                if rng.random() < 0.7:
                    R.append({"year": y, "ID": i, "N_FCODE": "15400" if y != "2024" else "15400",
                              "NF_INTK": float(np.exp(rng.normal(6.5, 0.7))), "N_MEAL_T": int(rng.choice([800, 1030, 1500]))})
        cont = content()
        extra = cont[cont.year == "2022"].assign(year="2024")
        cont = pd.concat([cont, extra], ignore_index=True)
        scr = pd.DataFrame({"year": c2.YEARS, "code": ["01001"] * 3, "name": ["쌀"] * 3})
        res = c2.run(pd.concat(P), pd.DataFrame(R), cont, scr, min_cell=30)
        s = res["scenarios"]["BREWED"]
        self.assertIn(s["holdout"]["verdict"], ("PASS", "FAIL"))
        self.assertIn(s["selection"]["chosen"], ("lognormal", "gamma", "empirical"))
        self.assertAlmostEqual(sum(s["events"]["n_events_p"].values()), 1.0, places=6)
        self.assertTrue(s["coverage"]["target_95pct_met"])
        d = c2.caffeine_day(s["params"], 1, 30, np.random.default_rng(0))
        self.assertIn(d["caf_status"], ("zero", "positive"))
