"""Synthetic-data tests for the FG-P2-002 fit, generator and validation code.
The data is random numbers only. None of it is derived from KNHANES or any real person."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import fitgraph_knhanes_model_fit as mf  # noqa: E402
import population_generator as pg  # noqa: E402
import validate_population as vp  # noqa: E402
import fitgraph_knhanes_audit as au  # noqa: E402
from test_knhanes_audit import synth, CFG  # noqa: E402


def synth_body(year, n=5000):
    df = synth(year, n=n, seed=7)
    rng = np.random.default_rng(year)
    # Make body composition internally consistent and related to sex, height and weight.
    male = df.sex == 1
    df["HE_ht"] = np.where(male, rng.normal(173, 6, n), rng.normal(161, 5.5, n)).round(1)
    bmi = np.where(male, rng.normal(24.5, 3, n), rng.normal(22, 3, n))
    df["HE_wt"] = (bmi * (df.HE_ht / 100) ** 2).round(1)
    pbf = np.where(male, 23, 30) + 0.8 * (bmi - 23) + 0.05 * (df.age - 40) + rng.normal(0, 4, n)
    df["BIA_PBF"] = pbf.round(1)
    df["BIA_BFM"] = (df.HE_wt * pbf / 100).round(1)
    df["BIA_FFM"] = (df.HE_wt - df.BIA_BFM + rng.normal(0, 0.3, n)).round(1)
    alm = 0.43 * df.BIA_FFM + rng.normal(0, 0.8, n)
    for c, f in (("BIA_LRA", .065), ("BIA_LLA", .064), ("BIA_LRL", .186), ("BIA_LLL", .185)):
        df[c] = (alm * f / .5).round(2)
    if year == 2024:
        df.loc[df.age < 40, [c for c in df.columns if c.startswith("BIA_")]] = np.nan
    grip = np.where(male, 40, 25) + 0.15 * (df.BIA_FFM - 48) + rng.normal(0, 4, n)
    for c in ("GS_mea_r_1", "GS_mea_r_2", "GS_mea_l_1", "GS_mea_l_2"):
        df[c] = (grip + rng.normal(0, 1.5, n)).round(1)
    cov = {2022: 10, 2023: 65, 2024: 40}[year]
    df.loc[df.age < cov, ["GS_mea_r_1", "GS_mea_r_2", "GS_mea_l_1", "GS_mea_l_2"]] = np.nan
    return df


class FitGenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {str(y): synth_body(y) for y in (2022, 2023, 2024)}
        frames = {y: mf.prep_year(f.copy(), y) for y, f in cls.raw.items()}
        cls.params = {"params": mf.fit(frames, 30)}
        cls.audit = {"years": {y: au.audit_year(f.copy(), y, CFG) for y, f in cls.raw.items()},
                     "pooled": au.audit_pooled({y: f.copy() for y, f in cls.raw.items()}, CFG)}

    def test_sex_age_shares_sum_to_one(self):
        p = [v for v in self.params["params"]["sex_age5"]["p"].values() if isinstance(v, float)]
        self.assertAlmostEqual(sum(p), 1.0, places=6)

    def test_sex_age_share_matches_hand_calc(self):
        frames = {y: mf.prep_year(f.copy(), y) for y, f in self.raw.items()}
        P = mf.pool(frames, ["2022", "2023", "2024"], ["wt_itvex"])
        m = P["pop"]
        cell = m & (P.sex == 2) & P.age.between(30, 34)
        exp = P.loc[cell, "wt_itvex"].sum() / P.loc[m, "wt_itvex"].sum()
        self.assertAlmostEqual(self.params["params"]["sex_age5"]["p"]["2|30-34"], exp, places=10)

    def test_covariances_psd_and_pbf_slope_recovered(self):
        for cell in self.params["params"]["hw"]["pooled_2022_2024"].values():
            if "psd" in cell:
                self.assertTrue(cell["psd"])
        f = self.params["params"]["pbf"]["primary_2022_wt_bia"]["1"]
        self.assertGreater(f["r2"], 0.2)
        self.assertIn("HE_wt", f["coef"])

    def test_bia_weight_gap_small_in_consistent_synthetic(self):
        g = self.params["params"]["bia_weight_gap"]["2022"]
        self.assertLess(abs(g["mean"]), 0.1)

    def test_nonresponse_groups_reported(self):
        nr = self.params["params"]["be5_nonresponse"]
        self.assertIn("nonresp(9)", nr)
        self.assertIn("rt(2-6)", nr)

    def test_generator_identity_and_constraints(self):
        gen, meta = pg.generate(self.params, 3000, 11)
        self.assertLess((gen.FM + gen.FFM - gen.HE_wt).abs().max(), 0.05)
        self.assertTrue((gen.ALM <= gen.FFM + 1e-9).all())
        self.assertTrue(gen.BIA_PBF.between(3, 60).all())
        self.assertTrue(set(gen.BE5_1.unique()) <= {2, 3, 4, 5, 6})
        self.assertNotIn("ID", gen.columns)

    def test_generator_reproducible_with_seed(self):
        a, _ = pg.generate(self.params, 200, 5)
        b, _ = pg.generate(self.params, 200, 5)
        c, _ = pg.generate(self.params, 200, 6)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(a.equals(c))

    def test_validation_runs_and_reproduction_passes(self):
        with tempfile.TemporaryDirectory() as td:
            pp, ap_, out = Path(td) / "p.json", Path(td) / "a.json", Path(td) / "v.json"
            pp.write_text(json.dumps(self.params, default=float), encoding="utf-8")
            ap_.write_text(json.dumps(self.audit, default=float), encoding="utf-8")
            vp.main(["--params", str(pp), "--audit", str(ap_), "--n", "8000", "--out", str(out)])
            rep = json.loads(out.read_text(encoding="utf-8"))
        s = rep["summary"]
        for k in ("reproduction.R1", "reproduction.R2", "reproduction.R4", "constraints.C1", "constraints.C2"):
            self.assertTrue(s[k], k)

    def test_grip_is_max_of_trials_and_2024_under40_absent(self):
        g = self.params["params"]["grip"]
        frames = {y: mf.prep_year(f.copy(), y) for y, f in self.raw.items()}
        F = frames["2022"]
        m = F["pop"] & F["GRIP"].notna() & (F.sex == 1) & F.age.between(30, 39)
        exp = np.average(F.loc[m, "GRIP"], weights=F.loc[m, "wt_itvex"])
        self.assertAlmostEqual(g["2022"]["cells"]["1|30-39"]["mean"], exp, places=8)
        raw = self.raw["2022"].loc[F.index[m][0], ["GS_mea_r_1", "GS_mea_r_2", "GS_mea_l_1", "GS_mea_l_2"]]
        self.assertEqual(F.loc[F.index[m][0], "GRIP"], raw.max())
        self.assertEqual(g["2024"]["cells"]["1|18-29"]["n_unweighted"], mf.SUP)
        self.assertGreater(g["2022"]["reg_ffm_1"]["coef"]["BIA_FFM"], 0)

    def test_params_contain_no_row_values(self):
        txt = json.dumps(self.params, default=float)
        self.assertNotIn(self.raw["2022"]["ID"].iloc[0], txt)
        self.assertNotIn('"min"', txt)
        self.assertNotIn('"max"', txt)


if __name__ == "__main__":
    unittest.main()
