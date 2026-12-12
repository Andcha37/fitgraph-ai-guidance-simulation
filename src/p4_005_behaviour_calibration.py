"""FG-P4-005 behaviour kernels (docs/validation_p3_007_prereg.md B1-B6). Effective (population-mean) kernels: acceptance and
execution are not separately identified by these trials; the D/J decomposition is rescaled to match them.

B1 sessions   Gavanda 2025 JSCR 39:1129 (G2): 10 weeks, 3x/week; adherence APP 81.2 % vs PDF 52.2 % (n 79, abstract).
              U = adherence * 3; Delta U = J_eff (R - U_A) with R = 3 -> J_eff. Validation: Suzuki 2025 (G1) sessions/week
              3.2 +- 2.0 vs 2.2 +- 2.0 (33/33), R = 3/week.
B2 decline    HeartSteps refit (calibration/p4_005_heartsteps.json): h per item.
B3 carry-over G3 (J Phys Act Health 2023, PMID 37076244): between-group b = 0.71 days/week at 4 weeks (coaching on),
              0.15 at 8 weeks (4 weeks after coaching stopped) -> weekly retention rho = (0.15/0.71)^(1/4).
              Direction check: Vetrovsky 2022 follow-up/post 413/926.
B4 psi_A      Krukowski 2024 corrected (OSF j9duf csv, local): random-effects d of feedback vs no feedback on PA; Delta
              sessions/week = d * SD (SD 2.0 sessions/week from G1) -> psi_A = Delta / 1 session.
B5 logging    G15 (Front Sports Act Living 2026, 389,481 app users): beginners S(52 wk) 10.1 %, median drop-out 19 wk;
              intermediate 18.3 %, advanced 25.8 % at 52 wk -> Weibull (shape from beginners, scale per level).
B6 sleep      JITAI 2024 JMIR e49669 Table 1: feedback +40 min (SE 16), feedback x day -4 min/day -> mean over the 7 days
              after one item = 40 - 4*3 = 28 min vs a 30-min item -> J_eff; caffeine: Knerr 2026 565 -> 233 mg/day (motivated
              reducers, upper bound)."""
from __future__ import annotations

import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")
OLD = dict(pD=(0.275, 0.448, 0.102, 0.175, 0.0), p_exec_accept=0.52, p_exec_later=0.25, J_mean=0.7, modify_factor=0.5)


def old_j_eff() -> float:
    p = OLD
    return p["pD"][0] * p["p_exec_accept"] * p["J_mean"] + p["pD"][1] * p["p_exec_later"] * p["J_mean"] + \
        p["pD"][2] * p["p_exec_accept"] * p["J_mean"] * p["modify_factor"]


def b1() -> dict:
    R = 3.0
    uB, uA = 0.812 * R, 0.522 * R
    J = (uB - uA) / (R - uA)
    pred = J * (R - 2.2)
    se = math.sqrt(2.0 ** 2 / 33 + 2.0 ** 2 / 33)
    return dict(J_eff=J, U_A=uA, U_B=uB, validation_G1=dict(pred=pred, obs=1.0, se=se, z=(1.0 - pred) / se, pass_2se=abs(1.0 - pred) <= 2 * se),
                note="APP (guided by app) vs PDF (self-guided plan) on the same programme; transport: app guidance -> FitGraph Guidance")


def b3() -> dict:
    rho = (0.15 / 0.71) ** 0.25
    return dict(rho_week=rho, half_life_weeks=math.log(0.5) / math.log(rho), vetrovsky_followup_ratio=413 / 926)


def b4() -> dict:
    p = os.path.join(EXT, "krukowski2024_osf", "data_PA_feedback-yes-no_updated.csv")
    if not os.path.exists(p):
        return dict(status="not accessible")
    rows = [l.split(";") for l in open(p, encoding="utf-8-sig").read().strip().splitlines()[1:]]
    y = np.array([float(r[7].replace(",", ".")) for r in rows])
    v = np.array([float(r[8].replace(",", ".")) for r in rows])
    w = 1 / v
    yf = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - yf) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (len(y) - 1)) / c)
    wr = 1 / (v + tau2)
    d = float(np.sum(wr * y) / np.sum(wr))
    se = float(math.sqrt(1 / np.sum(wr)))
    sd = 2.0
    dc, lo, hi = 0.29, 0.16, 0.43                       # correction notice (PMC10885474), k = 10
    return dict(csv=dict(k=len(y), d=d, ci=(d - 1.96 * se, d + 1.96 * se), tau2=tau2,
                         verdict="does NOT reproduce the correction (d 0.29, I2 9 %): rows such as Fanning 2017 and Prestwich 2016 "
                                 "use SDs of 3.2-3.4 and 131-136 that are standard errors -> pre-correction values, not used"),
                published_corrected=(dc, lo, hi), sd_sessions=sd, delta_sessions=dc * sd, psi_A=min(1.0, dc * sd),
                psi_A_interval=(lo * sd, hi * sd), note="outcome units differ between studies (MVPA, steps, MET); transport to sessions/week via SD 2.0 (G1)")


def b5() -> dict:
    t50, s52 = 19.0, 0.101
    k = math.log(-math.log(s52) / math.log(2)) / math.log(52 / t50)
    lam_b = t50 / math.log(2) ** (1 / k)
    lam = {lev: 52.0 / (-math.log(s)) ** (1 / k) for lev, s in (("beginner", 0.101), ("intermediate", 0.183), ("advanced", 0.258))}
    return dict(shape=k, scale_weeks=lam, check_beginner_scale=lam_b,
                median_weeks={lev: l * math.log(2) ** (1 / k) for lev, l in lam.items()},
                note="app-recorded adherence (>= 1 workout/week, up to 6 missed weeks); stop of logging != stop of exercise")


def b6() -> dict:
    mean7 = 40 - 4 * 3
    return dict(sleep=dict(J_eff=min(1.0, mean7 / 30.0), mean_7d_min=mean7, first_night_min=40, short_prior_night_min=68),
                caffeine=dict(J_eff=(565 - 233) / 565, note="motivated reducers with symptoms; upper bound for a general population"))


def main() -> int:
    hs = json.load(open(os.path.join(ROOT, "calibration", "p4_005_heartsteps.json")))
    res = dict(old_J_eff=old_j_eff(), B1_sessions=b1(), B2_habituation=dict(h_per_item=hs["h_per_item"], source="HeartSteps refit",
               trend_ci=hs["walking_x_day"]["ci"], ratio_avg=hs["walking_average"]["ratio"]), B3_carry=b3(), B4_psiA=b4(), B5_logging=b5(), B6=b6())
    print(json.dumps(res, indent=1, default=float))
    json.dump(res, open(os.path.join(ROOT, "calibration", "p4_005_behaviour.json"), "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
