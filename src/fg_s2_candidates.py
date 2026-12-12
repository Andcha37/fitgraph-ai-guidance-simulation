"""FG step 2 (physiology) candidate values before any model change (docs/fg_decisions_pre_main.md, step 2).

Reads only calibration/fg_r2_estimates.json and literature numbers typed here. Nothing is fitted into the engine.

4 SMM time shape: 52-week tail of the linear-log form, and the c_M that reproduces Roberts 2026 78/10 exactly.
5 Strength scale: 1-year gain at the Steele 2023 minimal dose under OPL beta vs the free-scale RCT diagnostic.
6 Detraining: exponential retained fraction of the training gain, exp(-t / tau), from SMD ratios
  (Encarnacao 2022 1RM; Grgic 2022 muscle size, older adults). SMD ratio = fraction assumes equal SD scale (transfer).
"""
from __future__ import annotations

import json
import math
import os
import sys

from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_reset_physio as fp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(ROOT, "calibration", "fg_r2_estimates.json")
OUT = os.path.join(ROOT, "calibration", "fg_s2_candidates.json")

STEELE_FIT20 = (0.30, 0.50)          # printed 1-year gain range (already S-V1)
# Encarnacao 2022 (Muscles 1(1):1), Hedges g vs baseline: post-RT; 16-24 (mid 20), 32, 48 weeks of detraining
ENC = dict(chest=dict(post=4.43, dt={20: 1.99, 32: 1.81, 48: 1.01}),
           leg=dict(post=4.47, dt={20: 3.16, 32: 2.34, 48: 1.16}))
# Grgic 2022 (PMC9657634): gain d 0.99; loss vs post d (CI) for 12-24 (mid 18) and 31-52 (mid 41.5) weeks
GRGIC = dict(gain=0.99, sub={18.0: (-0.60, -1.21, 0.01), 41.5: (-1.11, -1.75, -0.47)}, overall=(-0.83, -1.30, -0.36))


def smm_tail(r2):
    h = r2["hypertrophy_shape"]
    g = h["g_median"]
    obs78 = h["H_V1"]["loglin"]["median"]["ratio_obs"]["78"]
    P = lambda w, c: c * math.log1p(g * w / c)
    c_rob = brentq(lambda c: P(78, c) / P(10, c) - obs78, 0.01, 50.0)
    out = {}
    for lab, c in [("ci_lo", h["fits"]["loglin"]["ci"][0]), ("reference", h["fits"]["loglin"]["c_M"]),
                   ("roberts_exact", c_rob), ("ci_hi", h["fits"]["loglin"]["ci"][1])]:
        out[lab] = dict(c_M=c, r52_26=P(52, c) / P(26, c), r52_12=P(52, c) / P(12, c), r78_10=P(78, c) / P(10, c))
    out["roberts_obs_78_10"] = obs78
    out["benito_person_trajectory_kg"] = r2["smm_level"]["by_shape"]["loglin"]["benito_person_trajectory_kg"]
    return out


def strength_scale(r2):
    st = r2["strength"]
    beta = st["beta_median_arms"]
    g1 = fp.W_LOAD_HIGH * float(fp.f_s(1.0))
    fb = st["free_beta_diagnostic"]
    opts = {"opl_reference": (beta, st["c_S"]), "rct_free_scale": (beta * fb["beta_scale"], fb["c_S"]),
            "opl_untrained": (beta, st["by_status"]["untrained"]["c_S"]), "opl_trained": (beta, st["by_status"]["trained"]["c_S"])}
    out = {}
    for k, (b, c) in opts.items():
        gain = {w: math.exp(b * math.log1p(g1 * w / c)) - 1 for w in (12, 26, 52, 104)}
        out[k] = dict(beta=b, c_S=c, gain=gain, ratio_104_52=gain[104] / gain[52],
                      in_steele_printed=STEELE_FIT20[0] <= gain[52] <= STEELE_FIT20[1])
    out["lr_chi2_free_scale"] = st["m2ll"] - fb["m2ll"]
    out["lr_p_df1"] = math.erfc(math.sqrt(out["lr_chi2_free_scale"] / 2))
    return out


def fit_tau(pts):
    f = lambda tau: sum((math.log(r) + t / tau) ** 2 for t, r in pts)
    return minimize_scalar(f, bounds=(1.0, 1000.0), method="bounded").x


def detraining():
    pts = {k: [(t, v / d["post"]) for t, v in d["dt"].items()] for k, d in ENC.items()}
    strength = dict(points=pts, tau_pooled=fit_tau(pts["chest"] + pts["leg"]),
                    tau_chest=fit_tau(pts["chest"]), tau_leg=fit_tau(pts["leg"]))
    muscle = {}
    for t, (d, lo, hi) in GRGIC["sub"].items():
        row = {}
        for lab, x in (("point", d), ("ci_lo", lo), ("ci_hi", hi)):
            r = 1 + x / GRGIC["gain"]
            row[lab] = dict(retained=r, tau=(-t / math.log(r)) if 0 < r < 1 else None)
        muscle[str(t)] = row
    return dict(strength=strength, muscle=muscle)


def main():
    r2 = json.load(open(R2, encoding="utf-8"))
    out = dict(schema="fg_s2_candidates/1", smm_tail=smm_tail(r2), strength_scale=strength_scale(r2), detraining=detraining())
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
