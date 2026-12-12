"""Synthetic-data tests for fitgraph_knhanes_audit.py.

All data here is generated with random numbers. It isn't derived from KNHANES
or any real person. It only exercises the code paths and checks the privacy rules.
Run: python -m unittest discover -s tests -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fitgraph_knhanes_audit as audit  # noqa: E402

CFG = json.loads((ROOT / "config" / "knhanes_variables.json").read_text(encoding="utf-8"))


def synth(year: int, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + year)
    df = pd.DataFrame({
        "ID": [f"S{year}{i:06d}" for i in range(n)],
        "year": year,
        "kstrata": rng.integers(1, 21, n),
        "sex": rng.choice([1, 2], n),
        "age": rng.integers(1, 81, n),
        "BE5_1": rng.choice([1, 2, 3, 4, 5, 6, 9], n, p=[.55, .1, .1, .1, .05, .08, .02]),
        "wt_itvex": rng.uniform(500, 5000, n),
        "wt_tot": rng.uniform(500, 5000, n),
        "HE_ht": rng.normal(166, 9, n).round(1),
        "HE_wt": rng.normal(66, 12, n).round(1),
        "HE_wc": rng.normal(82, 10, n).round(1),
        "N_EN": rng.gamma(9, 220, n), "N_PROT": rng.gamma(8, 9, n),
        "N_CHO": rng.gamma(9, 30, n), "N_FAT": rng.gamma(6, 8, n),
        "BIA_ex": rng.choice([1, 2, 3], n, p=[.9, .05, .05]),
        "BIA_FFM": rng.normal(48, 9, n), "BIA_BFM": rng.normal(18, 6, n), "BIA_PBF": rng.normal(27, 7, n),
        "BIA_LRA": rng.normal(2.6, .6, n), "BIA_LLA": rng.normal(2.5, .6, n),
        "BIA_LRL": rng.normal(8, 1.5, n), "BIA_LLL": rng.normal(7.9, 1.5, n),
    })
    df["psu"] = [f"{h:03d}{rng.integers(1, 4)}" for h in df["kstrata"]]
    if year == 2022:
        df["wt_bia"] = rng.uniform(500, 5000, n)
        df["wt_biant"] = rng.uniform(500, 5000, n)
    if year in (2022, 2023):
        df["BP16_1"] = rng.choice([5, 6, 7, 8, 9, 99], n)
        df["BP16_2"] = rng.choice([6, 7, 8, 9, 10, 88], n)
    else:
        for v in ["BP16_11", "BP16_13", "BP16_21", "BP16_23"]:
            df[v] = rng.choice(list(range(0, 24)) + [99], n)
        for v in ["BP16_12", "BP16_14", "BP16_22", "BP16_24"]:
            df[v] = rng.choice([0, 15, 30, 45, 99], n)
        under40 = df["age"] < 40
        for v in [c for c in df.columns if c.startswith("BIA_")]:
            df.loc[under40, v] = np.nan
    return df


class AuditTests(unittest.TestCase):
    def test_population_filter_counts(self):
        df = synth(2022)
        r = audit.audit_year(df, "2022", CFG)
        exp = int((df.age.between(18, 64) & df.sex.isin([1, 2]) & df.BE5_1.isin([2, 3, 4, 5, 6])).sum())
        self.assertEqual(r["filter"]["n_population"], exp)
        self.assertEqual(r["filter"]["n_age_18_64"], int(df.age.between(18, 64).sum()))

    def test_weighted_mean_matches_hand_calc(self):
        df = synth(2022)
        r = audit.audit_year(df, "2022", CFG)
        pop = df.age.between(18, 64) & df.BE5_1.isin([2, 3, 4, 5, 6])
        m = np.average(df.loc[pop, "HE_ht"], weights=df.loc[pop, "wt_itvex"])
        got = r["domains"]["anthropometry"]["variables"]["HE_ht"]["weighted_mean"]
        self.assertAlmostEqual(got, m, places=8)

    def test_special_missing_excluded(self):
        df = synth(2023)
        r = audit.audit_year(df, "2023", CFG)
        pop = df.age.between(18, 64) & df.BE5_1.isin([2, 3, 4, 5, 6])
        ok = pop & ~df.BP16_1.isin([88, 99])
        s = r["domains"]["sleep"]["variables"]["BP16_1"]
        self.assertEqual(s["n_unweighted"], int(ok.sum()))
        self.assertLess(s["weighted_quantiles"]["p95"], 88)

    def test_bia_2024_uses_itvex_and_40plus_only(self):
        df = synth(2024)
        r = audit.audit_year(df, "2024", CFG)
        bc = r["domains"]["body_composition"]
        self.assertEqual(bc["weight_var"], "wt_itvex")
        self.assertIn("INFERRED", bc["weight_note"])
        pop = df.age.between(40, 64) & df.BE5_1.isin([2, 3, 4, 5, 6]) & (df.BIA_ex == 1)
        self.assertEqual(bc["variables"]["BIA_FFM"]["n_unweighted"], int(pop.sum()))
        self.assertIn("BP16_11", r["domains"]["sleep"]["variables"])
        self.assertNotIn("BP16_1", r["domains"]["sleep"]["variables"])

    def test_bia_2022_uses_wt_bia(self):
        r = audit.audit_year(synth(2022), "2022", CFG)
        self.assertEqual(r["domains"]["body_composition"]["weight_var"], "wt_bia")

    def test_pooled_weights_use_psu_ratio(self):
        frames = {str(y): synth(y, n=2000) for y in (2022, 2023, 2024)}
        # Give 2024 fewer PSUs so the ratios differ across years.
        frames["2024"]["psu"] = frames["2024"]["psu"].str[:3] + "1"
        cnt = {y: f["psu"].nunique() for y, f in frames.items()}
        tot = sum(cnt.values())
        r = audit.audit_pooled(frames, CFG)
        self.assertEqual(r["pooling"]["psu_counts"], cnt)
        parts = []
        for y, f in frames.items():
            pop = f.age.between(18, 64) & f.BE5_1.isin([2, 3, 4, 5, 6])
            parts.append(pd.DataFrame({"y": f.loc[pop, "HE_wt"], "w": f.loc[pop, "wt_itvex"] * cnt[y] / tot}))
        p = pd.concat(parts)
        self.assertAlmostEqual(r["domains"]["anthropometry"]["variables"]["HE_wt"]["weighted_mean"],
                               np.average(p.y, weights=p.w), places=8)
        self.assertNotIn("body_composition", r["domains"])
        self.assertNotIn("sleep", r["domains"])

    def test_alm_is_sum_of_limbs(self):
        df = synth(2022)
        r = audit.audit_year(df, "2022", CFG)
        pop = df.age.between(18, 64) & df.BE5_1.isin([2, 3, 4, 5, 6]) & (df.BIA_ex == 1)
        alm = df[["BIA_LRA", "BIA_LLA", "BIA_LRL", "BIA_LLL"]].sum(axis=1)
        m = np.average(alm[pop], weights=df.loc[pop, "wt_bia"])
        self.assertAlmostEqual(r["domains"]["body_composition"]["variables"]["BIA_ALM"]["weighted_mean"], m, places=8)

    def test_small_cells_suppressed(self):
        df = synth(2022, n=200)
        cfg = json.loads(json.dumps(CFG))
        cfg["disclosure"]["min_cell_unweighted"] = 1000
        r = audit.audit_year(df, "2022", cfg)
        self.assertEqual(r["domains"]["anthropometry"]["variables"]["HE_ht"]["status"], audit.SUPPRESSED)
        self.assertNotIn("weighted_mean", r["domains"]["anthropometry"]["variables"]["HE_ht"])

    def test_linearization_se_srs_case(self):
        # One stratum with every unit its own PSU and equal weights gives the
        # textbook SE: sd * sqrt(n/(n-1)) / sqrt(n).
        rng = np.random.default_rng(1)
        n = 500
        y = pd.Series(rng.normal(10, 2, n))
        w = pd.Series(np.ones(n))
        se, lonely = audit.taylor_se_domain_mean(y, w, pd.Series(True, index=y.index),
                                                 pd.Series(1, index=y.index), pd.Series(range(n)))
        expect = y.std(ddof=0) * math.sqrt(n / (n - 1)) / math.sqrt(n)
        self.assertAlmostEqual(se, expect, places=10)
        self.assertEqual(lonely, 0)

    def test_output_has_no_row_level_values(self):
        df = synth(2022)
        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / "data"
            data.mkdir()
            df.to_csv(data / "HN22_ALL.csv", index=False)
            out = Path(td) / "out.json"
            audit.main(["--data-dir", str(data), "--years", "2022", "--out", str(out)])
            text = out.read_text(encoding="utf-8")
        self.assertNotIn(df["ID"].iloc[0], text)
        self.assertNotIn('"min"', text)
        self.assertNotIn('"max"', text)
        # No individual height value should appear verbatim as a reported number.
        rep = json.loads(text)
        self.assertNotIn("rows", rep["years"]["2022"])

    def test_sleep_duration_wraps_midnight(self):
        src = {"bh": pd.Series([23, 1, 22, 24]), "bm": pd.Series([30, 0, 0, 0]),
               "wh": pd.Series([7, 9, 6, 8]), "wm": pd.Series([0, 30, 0, 0])}
        d = audit.compute_derived({"kind": "sleep_duration", "bed_h": "bh", "bed_m": "bm",
                                   "wake_h": "wh", "wake_m": "wm"}, src)
        self.assertEqual(d.round(6).tolist(), [7.5, 8.5, 8.0, 8.0])
        b = audit.compute_derived({"kind": "clock_shift", "h": "bh", "m": "bm", "origin": 18}, src)
        self.assertEqual(b.round(6).tolist(), [5.5, 7.0, 4.0, 6.0])

    def test_2024_sleep_clock_parts_not_averaged(self):
        df = synth(2024)
        r = audit.audit_year(df, "2024", CFG)
        sv = r["domains"]["sleep"]["variables"]
        self.assertTrue(sv["BP16_11"]["clock_component"])
        self.assertNotIn("weighted_mean", sv["BP16_11"])
        pop = df.age.between(18, 64) & df.BE5_1.isin([2, 3, 4, 5, 6])
        ok = pop & ~df[["BP16_11", "BP16_12", "BP16_13", "BP16_14"]].isin([88, 99]).any(axis=1)
        bed = (df.BP16_11 + df.BP16_12 / 60) % 24
        wake = (df.BP16_13 + df.BP16_14 / 60) % 24
        dur = (wake - bed) % 24
        self.assertAlmostEqual(sv["SLP_WD"]["weighted_mean"],
                               np.average(dur[ok], weights=df.loc[ok, "wt_itvex"]), places=8)
        self.assertIn("SLP_WEEK", sv)

    def test_strata_by_sex_and_age(self):
        df = synth(2022, n=6000)
        r = audit.audit_year(df, "2022", CFG)
        st = r["domains"]["anthropometry"]["by_stratum"]
        self.assertIn("sex=1", st)
        self.assertIn("sex=2|age=30-39", st)
        m = df.age.between(18, 64) & df.BE5_1.isin([2, 3, 4, 5, 6]) & (df.sex == 2) & df.age.between(30, 39)
        got = st["sex=2|age=30-39"]
        if got["n_unweighted"] != audit.SUPPRESSED:
            exp = np.average(df.loc[m, "HE_ht"], weights=df.loc[m, "wt_itvex"])
            self.assertAlmostEqual(got["variables"]["HE_ht"]["weighted_mean"], exp, places=8)
        self.assertIn("weighted_correlation_complete_cases", st["sex=1"])
        self.assertNotIn("weighted_correlation_complete_cases", st["sex=1|age=18-29"])
        self.assertIn("BE5_1", r["domains"]["resistance_training"]["by_stratum"]["sex=1"]["variables"])

    def test_bia_2024_strata_under_40_suppressed(self):
        r = audit.audit_year(synth(2024, n=6000), "2024", CFG)
        st = r["domains"]["body_composition"]["by_stratum"]
        self.assertEqual(st["sex=1|age=18-29"]["n_unweighted"], audit.SUPPRESSED)

    def test_decode_handles_truncated_multibyte(self):
        # '가나' in cp949, cut off in the middle of the second character.
        bad = "가나".encode("cp949")[:-1]
        df = pd.DataFrame({"txt": [bad, b"A001", None], "num": [1.0, 2.0, 3.0]})
        out = audit.decode_byte_columns(df)
        self.assertTrue(out["txt"].iloc[0].startswith("가"))
        self.assertEqual(out["txt"].iloc[1], "A001")
        self.assertEqual(out["num"].tolist(), [1.0, 2.0, 3.0])

    def test_refuses_data_dir_inside_repo(self):
        with self.assertRaises(SystemExit):
            audit.assert_outside_repo(ROOT / "results")


if __name__ == "__main__":
    unittest.main()
