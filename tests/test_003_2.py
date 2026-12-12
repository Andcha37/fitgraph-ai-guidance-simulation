"""FG-P2-003-2 synthetic tests: provisional SMM, body-score copula, grip analysis, caffeine domestic rules, generator options."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import caffeine_v2 as c2  # noqa: E402
import fitgraph_knhanes_grip_bodycomp as gb  # noqa: E402
import generate_population_v2 as g2  # noqa: E402
import smm_model as smm  # noqa: E402
import strength_model_v2 as s2  # noqa: E402


def pop(n=600, seed=0):
    r = np.random.default_rng(seed)
    w = r.normal(70, 12, n).clip(40, 140)
    pbf = r.normal(25, 6, n).clip(5, 50)
    fm = w * pbf / 100
    ffm = w - fm
    return pd.DataFrame({"sex": r.choice([1, 2], n), "age": r.integers(18, 65, n), "HE_ht": r.normal(168, 8, n), "HE_wt": w,
                         "BIA_PBF": pbf, "FM": fm, "FFM": ffm, "ALM": ffm * 0.42})


class ProvisionalSMMTests(unittest.TestCase):
    def test_hand_calculation_fixture(self):
        self.assertAlmostEqual(float(smm.eq_predict("KIM2002_M3", [25.0], [30], [1])[0]), 29.23, places=6)
        self.assertAlmostEqual(float(smm.eq_predict("KIM2002_M3", [25.0], [30], [2])[0]), 28.62, places=6)
        self.assertAlmostEqual(float(smm.eq_predict("KIM2002_M1", [25.0], [30], [1])[0]), 1.19 * 25 - 1.01)
        self.assertAlmostEqual(float(smm.eq_predict("MCCARTHY2023", [25.0], [30], [1])[0]), 1.12 * 25 - 0.63)

    def test_units_and_codes(self):
        with self.assertRaises(ValueError):
            smm.eq_predict("KIM2002_M3", [25.0], [30], [0])
        with self.assertRaises(ValueError):
            smm.eq_predict("KIM2002_M3", [-1.0], [30], [1])
        with self.assertRaises(ValueError):
            smm.eq_predict("KIM2002_M3", [np.nan], [30], [1])

    def test_links(self):
        alm, age = np.array([20.0, 20.0, 20.0]), np.array([30, 52, 57])
        a0, ap0, ex0 = smm.link_alst(alm, age, "P0")
        np.testing.assert_allclose(a0, alm)
        a1, ap1, ex1 = smm.link_alst(alm, age, "P1")
        np.testing.assert_allclose(a1, [20.0, 20 - 0.67, 20 - 0.77], atol=1e-9)
        self.assertEqual(ap1.tolist(), [False, True, True])
        a2, ap2, ex2 = smm.link_alst(alm, age, "P1_EXT")
        np.testing.assert_allclose(a2, 20 - 0.72, atol=1e-9)
        self.assertEqual(ex2.tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            smm.link_alst(alm, age, "P9")

    def test_generation_constraints_and_separation(self):
        p = pop()
        for sc in smm.SMM_SCENARIOS:
            g, m = smm.add_smm_provisional(p, sc, 1)
            v = g.SMM_est_provisional_kg
            self.assertTrue(((v > 0) & (v <= g.FFM + 0.005)).all())
            np.testing.assert_allclose(g.SMM_pct_provisional, 100 * v / g.HE_wt, atol=0.02)
            self.assertTrue((g.smm_validation == "UNVALIDATED_TRANSFER").all())
            self.assertNotIn("SMM_kg", g.columns)            # verified column not created by the provisional path
            self.assertEqual(m["status"], "PROVISIONAL")
        a, _ = smm.add_smm_provisional(p, "P0", 5)
        b, _ = smm.add_smm_provisional(p, "P0", 5)
        pd.testing.assert_frame_equal(a, b)

    def test_redraw_cap(self):
        p = pop(20)
        p["FFM"] = 0.5                                       # impossible: SMM must exceed FFM
        with self.assertRaises(RuntimeError):
            smm.add_smm_provisional(p, "P0", 1, max_draws=20)


class BodyCopulaTests(unittest.TestCase):
    def sp(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_strength_v2 import synth
        return synth()

    def test_psd_and_marginals(self):
        sp = self.sp()
        R = s2.corr_lambda(sp, 1, 0.75)
        s2.body_corr_factor(R, 0.4)
        with self.assertRaises(ValueError):
            s2.body_corr_factor(R, 0.9)
        r = np.random.default_rng(2)
        n = 8000
        p = pd.DataFrame({"sex": r.choice([1, 2], n), "age": r.integers(18, 65, n).astype(float), "HE_wt": r.uniform(55, 95, n)})
        A = r.standard_normal(n)
        a, _ = s2.add_strength_v2(p, sp, 4, "Q_T1", 0.75, rho=0.0)
        b, _ = s2.add_strength_v2(p, sp, 4, "Q_T1", 0.75, rho=0.4, body_score=A)
        for l in s2.LIFTS:
            np.testing.assert_allclose(np.quantile(a[f"latent_e1rm_{l}_kg"], [.25, .5, .75]),
                                       np.quantile(b[f"latent_e1rm_{l}_kg"], [.25, .5, .75]), rtol=0.03)
        self.assertGreater(np.corrcoef(A, np.log(b.latent_e1rm_bench_kg / b.HE_wt))[0, 1], 0.2)
        with self.assertRaises(ValueError):
            s2.add_strength_v2(p, sp, 4, "Q_T1", 0.75, rho=0.2)          # rho without body score


class GripTests(unittest.TestCase):
    def test_analyse(self):
        r = np.random.default_rng(3)
        n = 1500
        d = pd.DataFrame({"sex": r.choice([1, 2], n), "age": r.integers(18, 65, n), "HE_ht": r.normal(168, 8, n),
                          "wt_bia": r.uniform(1, 2, n), "psu": r.integers(0, 100, n), "BE5_1": r.choice([2, 3, 4, 5, 6], n)})
        d["HE_wt"] = r.normal(70, 10, n)
        d["logW"] = np.log(d.HE_wt)
        d["BIA_FFM"] = d.HE_wt * 0.75 + r.normal(0, 3, n)
        d["ALM"] = d.BIA_FFM * 0.42 + r.normal(0, 1, n)
        d["GRIP"] = np.exp(1.5 + 0.06 * d.ALM + r.normal(0, 0.12, n))
        for c in (3, 4, 5, 6):
            d[f"rt{c}"] = (d.BE5_1 == c).astype(float)
        out = gb.analyse(d)
        self.assertGreater(out["1"]["partial_R2"]["ALM_given_M0"], 0.05)
        self.assertLess(out["1"]["M1"]["cv_rmse_psu5"], out["1"]["M0"]["cv_rmse_psu5"])
        self.assertIn("ALM", out["1"]["M1"]["vif"])


class CaffeineDomesticTests(unittest.TestCase):
    def test_no_unconfirmed_conversion(self):
        with self.assertRaises(ValueError):
            c2.per_serving_to_100g(125, None)                   # KCA cup value without a confirmed weight
        with self.assertRaises(ValueError):
            c2.per_serving_to_100g(125, 355, "mL")               # mL without density
        self.assertAlmostEqual(c2.per_serving_to_100g(48, 12.0), 400.0)
        self.assertAlmostEqual(c2.per_serving_to_100g(30, 100, "mL", 1.0), 30.0)

    def test_apply_domestic_override(self):
        rows = []
        for y in ("2022", "2023"):
            r = {k: None for k in c2.V2_COLS}
            r.update(year=y, code="15087", name="커피, 아메리카노(2샷)", caffeine_mg_per_100g=40.0, match_type="foreign_category", quantity_unit="g")
            rows.append(r)
        t = c2.apply_domestic(pd.DataFrame(rows))
        self.assertTrue((t.caffeine_mg_per_100g == 42.5).all())
        self.assertTrue((t.match_type == "domestic_category").all())
        bad = [{**c2.DOMESTIC_ROWS[0], "caffeine_mg_per_100g": -1}]
        with self.assertRaises(ValueError):
            c2.apply_domestic(pd.DataFrame(rows), bad)


class GeneratorOptionTests(unittest.TestCase):
    def test_scenarios_keep_other_modules(self):
        p, sp, cp = g2.demo_params()
        a, pa = g2.generate_population_v2(p, sp, cp, None, 300, 9, {"smm_scenario": "P0"})
        b, pb = g2.generate_population_v2(p, sp, cp, None, 300, 9, {"smm_scenario": "P1_EXT"})
        same = g2.BASE_COLS + [c for c in a if c.startswith("latent_e1rm") or c.startswith("caf_")]
        pd.testing.assert_frame_equal(a[same], b[same])
        self.assertFalse(np.allclose(a.SMM_est_provisional_kg, b.SMM_est_provisional_kg))
        self.assertTrue(a.SMM_kg.isna().all())                   # verified column stays null
        c, pc = g2.generate_population_v2(p, sp, cp, None, 300, 9, {"strength_dependence": "body_rho_0.4"})
        pd.testing.assert_frame_equal(a[g2.BASE_COLS], c[g2.BASE_COLS])
        self.assertIn("SENSITIVITY", pc["modules"]["strength"]["dependence_status"])
        d, _ = g2.generate_population_v2(p, sp, cp, None, 300, 9, {"smm_scenario": "none"})
        self.assertTrue(d.SMM_est_provisional_kg.isna().all())


if __name__ == "__main__":
    unittest.main()


class CaffeineContentSetTests(unittest.TestCase):
    def test_run_with_two_content_tables(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_caffeine_v2 import content
        rng = np.random.default_rng(8)
        P, R = [], []
        for y in c2.YEARS:
            n = 500
            ids = [f"{y}_{i}" for i in range(n)]
            P.append(pd.DataFrame({"year": y, "ID": ids, "age": rng.integers(18, 65, n), "sex": rng.choice([1, 2], n),
                                   "BE5_1": rng.choice([2, 3, 4, 5, 6], n), "wt_tot": rng.uniform(500, 1500, n),
                                   "HE_wt": rng.normal(68, 12, n), "psu": "1"}))
            for i in ids:
                R.append({"year": y, "ID": i, "N_FCODE": "01001", "NF_INTK": 200, "N_MEAL_T": 1200})
                if rng.random() < 0.7:
                    R.append({"year": y, "ID": i, "N_FCODE": "15400", "NF_INTK": float(np.exp(rng.normal(6.5, 0.7))), "N_MEAL_T": 900})
        base = pd.concat([content(), content()[content().year == "2022"].assign(year="2024")], ignore_index=True)
        dom = base.copy()
        dom.loc[dom.code == "15400", ["caffeine_mg_per_100g", "match_type"]] = [12.0, "domestic_category"]
        scr = pd.DataFrame({"year": c2.YEARS, "code": ["01001"] * 3, "name": ["쌀"] * 3})
        res = c2.run(pd.concat(P), pd.DataFrame(R), {"USDA": base, "DOMESTIC": dom}, scr)
        self.assertEqual(set(res["scenarios"]), {"USDA_BREWED", "USDA_UNIT_UNKNOWN", "DOMESTIC_BREWED", "DOMESTIC_UNIT_UNKNOWN"})
        self.assertIn("domestic_category", res["scenarios"]["DOMESTIC_BREWED"]["by_match_type"])
        m_u = res["scenarios"]["USDA_BREWED"]["descriptive_2022_2024"]["mean_mg_all_definite"]
        m_d = res["scenarios"]["DOMESTIC_BREWED"]["descriptive_2022_2024"]["mean_mg_all_definite"]
        self.assertAlmostEqual(m_d / m_u, 1.2, places=6)
