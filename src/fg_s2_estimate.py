"""FG-RESET-001 pre-main step 2 (S2) estimates (docs/fg_reset_001_s2_prereg.md S2-3).

tau_S (Encarnacao 2022), tau_M (Grgic 2022) from fg_s2_candidates; c_M scenario 1.697 (Roberts 78/10 exact) with kappa refit to
Benito (fg_r2_estimate.fit_kappa) and alpha_P refit to Morton (fg_r3_estimate.fit_alpha, isocaloric reference energy);
strength-scale scenario from the R2 free-scale diagnostic. Output: calibration/fg_s2_estimates.json.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_estimate as e2  # noqa: E402
import fg_r3_estimate as e3  # noqa: E402
import fg_s2_candidates as cand  # noqa: E402

ROOT = cand.ROOT
OUT = os.path.join(ROOT, "calibration", "fg_s2_estimates.json")


def main():
    r2 = json.load(open(cand.R2, encoding="utf-8"))
    tail = cand.smm_tail(r2)
    ss = cand.strength_scale(r2)
    dt = cand.detraining()
    g = r2["smm_level"]["g_B"]
    shape = r2["reference"]["smm_shape"]["value"]
    c_rob = tail["roberts_exact"]["c_M"]
    k_rob = e2.fit_kappa(shape, c_rob, g, e2.BENITO["target_kg"])
    a_rob = e3.fit_alpha(k_rob, c_rob, g, shape, energy="isocaloric")
    m_ref = dt["muscle"]["18.0"]["point"]
    m_slow = dt["muscle"]["41.5"]["ci_hi"]
    out = dict(
        schema="fg_s2_estimates/1", prereg="docs/fg_reset_001_s2_prereg.md",
        detraining=dict(
            tau_S=dict(reference=dt["strength"]["tau_pooled"], chest=dt["strength"]["tau_chest"], leg=dt["strength"]["tau_leg"],
                       points=dt["strength"]["points"], status="transfer (Encarnacao 2022 SMD ratios; equal SD scale assumed)"),
            tau_M=dict(reference=m_ref["tau"], retained_18wk=m_ref["retained"], slow_end=m_slow["tau"], fast_end=None,
                       fast_end_note="12-24 and 31-52 week CIs reach full loss: no finite fast end",
                       grgic=dt["muscle"], status="transfer (Grgic 2022 older adults, SMD ratio)")),
        smm_shape=dict(reference_c_M=tail["reference"]["c_M"], tail=tail,
                       scenario_roberts=dict(c_M=c_rob, kappa=k_rob, alpha_P=a_rob["alpha"], alpha_fit=a_rob, status="scenario")),
        strength_scale=dict(reference=dict(beta_scale=1.0, c_S=ss["opl_reference"]["c_S"]),
                            scenario_rct=dict(beta_scale=r2["strength"]["free_beta_diagnostic"]["beta_scale"],
                                              c_S=r2["strength"]["free_beta_diagnostic"]["c_S"], status="scenario"),
                            steele_1y=ss, lr_p=ss["lr_p_df1"]))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(dict(tau_S=o["detraining"]["tau_S"]["reference"], tau_M=o["detraining"]["tau_M"]["reference"],
                          tau_M_slow=o["detraining"]["tau_M"]["slow_end"], c_M_rob=o["smm_shape"]["scenario_roberts"]), indent=1))
