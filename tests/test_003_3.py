"""FG-P2-003-3 synthetic tests: SMM-conditional strength (B2/B1), nutrition joint model, generator v0.4."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import fitgraph_knhanes_nutrition_joint as fn  # noqa: E402
import nutrition_joint as nj  # noqa: E402
import strength_conditional_smm as cs  # noqa: E402
import strength_model_v2 as s2  # noqa: E402
from test_strength_v2 import synth  # noqa: E402


def smm_pop(n=6000, seed=0):
    r = np.random.default_rng(seed)
    sex = r.choice([1, 2], n)
    age = r.integers(18, 65, n).astype(float)
    w = np.where(sex == 1, 75, 58) * np.exp(r.normal(0, 0.15, n))
    smm = np.exp(np.log(np.where(sex == 1, 29, 18)) + 0.8 * np.log(w / np.where(sex == 1, 75, 58)) - 0.002 * (age - 40) + r.normal(0, 0.07, n))
    return pd.DataFrame({"sex": sex, "age": age, "HE_wt": w, "SMM_est_provisional_kg": smm, "smm_scenario": "P0",
                         "smm_validation": "UNVALIDATED_TRANSFER"})


class SMMConditionalTests(unittest.TestCase):
    def test_score_is_standard_normal_and_conditional(self):
        ref, new = smm_pop(40000, 1), smm_pop(20000, 2)
        cm = cs.fit_smm_conditional(ref)
        A = cs.smm_score(new, cm)
        self.assertLess(abs(A.mean()), 0.05)
        self.assertLess(abs(A.std() - 1), 0.05)
        # conditional on weight: the score is ~uncorrelated with log W
        self.assertLess(abs(np.corrcoef(A, np.log(new.HE_wt))[0, 1]), 0.05)

    def test_conditional_effect_direction(self):
        sp = synth()
        e0 = cs.conditional_effect(sp, 1, 30, 75, "B0", n=4000)
        self.assertEqual(e0["-1.5"], e0["1.5"])
        e4 = cs.conditional_effect(sp, 1, 30, 75, "B2_r0.4", n=4000)
        for l in s2.LIFTS:
            self.assertLess(e4["-1.5"][l], e4["0.0"][l])
            self.assertLess(e4["0.0"][l], e4["1.5"][l])

    def test_b2_generation_marginals_and_flags(self):
        sp = synth()
        p = smm_pop(8000, 3)
        cm = cs.fit_smm_conditional(smm_pop(40000, 4))
        a, ma = cs.add_strength_smm(p, sp, 5, cm, "B0")
        b, mb = cs.add_strength_smm(p, sp, 5, cm, "B2_r0.4")
        for l in s2.LIFTS:
            np.testing.assert_allclose(np.quantile(a[f"latent_e1rm_{l}_kg"], [.25, .5, .75]),
                                       np.quantile(b[f"latent_e1rm_{l}_kg"], [.25, .5, .75]), rtol=0.03)
        self.assertGreater(np.corrcoef(b.strength_smm_score, np.log(b.latent_e1rm_squat_kg / b.HE_wt))[0, 1], 0.2)
        self.assertTrue((b.strength_smm_input == "P0|UNVALIDATED_TRANSFER").all())
        self.assertTrue((a.strength_smm_input == "not_used").all())
        self.assertIn("EXPLORATORY", mb["status"])

    def test_b2_refuses_missing_smm_and_b1_refuses_without_beta(self):
        sp = synth()
        p = smm_pop(50, 6)
        p.loc[0, "SMM_est_provisional_kg"] = np.nan
        cm = cs.fit_smm_conditional(smm_pop(5000, 7))
        with self.assertRaises(ValueError):
            cs.add_strength_smm(p, sp, 1, cm, "B2_r0.2")
        with self.assertRaises(ValueError):
            cs.b1_shift([1.0], [1.0], None)
        self.assertAlmostEqual(float(cs.b1_shift([np.log(2)], [0.0], 0.5)[0]), 0.5 * np.log(2))

    def test_vector_r_psd(self):
        R = s2.corr_lambda(synth(), 1, 0.75)
        s2.body_corr_factor(R, [0.2, 0.3, 0.4])
        with self.assertRaises(ValueError):
            s2.body_corr_factor(R, [0.9, 0.9, 0.9])


def nutr_frame(n=4000, seed=0, year="2022"):
    r = np.random.default_rng(seed)
    sex = r.choice([1, 2], n)
    age = r.integers(18, 65, n).astype(float)
    w = np.where(sex == 1, 74, 58) * np.exp(r.normal(0, 0.15, n))
    em = np.exp(np.log(np.where(sex == 1, 2300, 1700)) + 0.3 * np.log(w / 66) + r.normal(0, 0.35, n))
    a1, a2 = np.exp(np.log(2.2) + r.normal(0, 0.3, n)), np.exp(np.log(0.65) + r.normal(0, 0.2, n))
    qF = 1 / (1 + a1 + a2)
    C, P, F = a1 * qF * em / 4, a2 * qF * em / 4, qF * em / 9
    E = em * (1 + r.normal(0.03, 0.04, n))
    return pd.DataFrame({"ID": [f"{year}{i}" for i in range(n)], "sex": sex, "age": age, "BE5_1": r.choice([2, 3, 4, 5, 6], n),
                         "HE_wt": w, "HE_ht": 168.0, "wt_tot": r.uniform(1, 3, n), "psu": "1", "N_EN": E, "N_CHO": C, "N_PROT": P, "N_FAT": F})


class NutritionTests(unittest.TestCase):
    def test_fit_generate_units(self):
        d = fn.prep({"2022": nutr_frame(5000, 1), "2023": nutr_frame(5000, 2, "2023")})
        params = nj.fit(d)
        rng = np.random.default_rng(3)
        for model, kind in (("N1", "emp"), ("N1", "mvn"), ("N2", "emp")):
            g = nj.generate(params, d.sex.to_numpy(), d.age.to_numpy(), d.HE_wt.to_numpy(), rng, model, kind)
            self.assertTrue((g[["N_EN_singleday", "N_CHO_singleday", "N_PROT_singleday", "N_FAT_singleday"]] > 0).all().all())
            np.testing.assert_allclose(g.N_share_C + g.N_share_P + g.N_share_F, 1.0, atol=1e-9)
            np.testing.assert_allclose(g.N_Emacro_singleday, 4 * g.N_CHO_singleday + 4 * g.N_PROT_singleday + 9 * g.N_FAT_singleday, atol=1e-6)
        with self.assertRaises(ValueError):
            nj.generate(params, d.sex.to_numpy()[:5], d.age.to_numpy()[:5], d.HE_wt.to_numpy()[:5], rng, "N9")

    def test_holdout_recovers_synthetic_truth(self):
        fr = {"2022": nutr_frame(5000, 1), "2023": nutr_frame(5000, 2, "2023"), "2024": nutr_frame(4000, 3, "2024")}
        D = fn.prep(fr)
        s = fn.data_summary(D)
        self.assertEqual(s["2022"]["zero_share"]["F"], 0.0)
        fit = D[D.year.isin(["2022", "2023"])]
        params = nj.fit(fit)
        ho = fn.holdout(params, D[D.year == "2024"], k=5)
        self.assertGreater(ho["N1_emp"]["cells_pass"], 0)
        self.assertTrue(ho["N1_emp"]["cells"]["1"]["pass"])
        self.assertIn(ho["selected"], ("N1_emp", "N1_mvn", "N2_emp"))

    def test_zero_policy_counts(self):
        f = nutr_frame(2000, 4)
        f.loc[:9, "N_FAT"] = 0.0
        d = fn.prep({"2022": f})
        p = nj.fit(d)
        tot = p["by_sex"]["1"]["zero_share_excluded"] + p["by_sex"]["2"]["zero_share_excluded"]
        self.assertGreater(tot, 0)


if __name__ == "__main__":
    unittest.main()


class GeneratorV04Tests(unittest.TestCase):
    def test_nutrition_and_b2_do_not_disturb_other_modules(self):
        import generate_population_v2 as g2
        p, sp, cp = g2.demo_params()
        nut = nj.fit(fn.prep({"2022": nutr_frame(3000, 1), "2023": nutr_frame(3000, 2, "2023")}))
        base, _ = g2.generate_population_v2(p, sp, cp, None, 300, 9)
        a, pa = g2.generate_population_v2(p, sp, cp, None, 300, 9, nutrition_params=nut)
        keep = g2.BASE_COLS + [c for c in base if c.startswith("latent_e1rm") or c.startswith("caf_") or c.startswith("SMM_est")]
        pd.testing.assert_frame_equal(base[keep], a[keep])
        self.assertTrue((a.N_EN_singleday > 0).all() and (a.N_PROT_singleday > 0).all())
        self.assertIn("N_EN_singleday_legacy_v0_3", a.columns)
        self.assertEqual(pa["modules"]["nutrition"]["status"], "GENERATED")
        ref, _ = g2.generate_population_v2(p, sp, cp, None, 3000, 77)
        cm = cs.fit_smm_conditional(ref)
        b, pb = g2.generate_population_v2(p, sp, cp, None, 300, 9, {"strength_dependence": "B2_r0.4"}, nutrition_params=nut, smm_conditional=cm)
        pd.testing.assert_frame_equal(a[g2.BASE_COLS + ["SMM_est_provisional_kg", "N_EN_singleday"]], b[g2.BASE_COLS + ["SMM_est_provisional_kg", "N_EN_singleday"]])
        self.assertFalse(np.allclose(a.latent_e1rm_squat_kg, b.latent_e1rm_squat_kg))
        self.assertIn("EXPLORATORY", pb["modules"]["strength"]["dependence_status"])
        self.assertIn("sleep_out_of_range", a.columns)
