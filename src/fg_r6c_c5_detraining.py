"""FG-RESET-001-R6-C stage 2, C5: how often the existing detraining law (S2: tau_S, tau_M while the 7-day stimulus is 0) acts,
for how long, and what it changes. No change to the law. Demo 10 persons (the pilot persons), R6-C reference, worlds 0 / A / B,
364 days; counterfactual = the same runs with tau_S = tau_M = None (the S2 scenario 'no decay').

  py -3.13 src/fg_r6c_c5_detraining.py   -> calibration/fg_r6c_c5_detraining.json
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fg_r2_checks as c2  # noqa: E402
import fg_reset_engine as fe  # noqa: E402
import fg_reset_physio as fp  # noqa: E402

OUT = os.path.join(fe.ROOT, "calibration", "fg_r6c_c5_detraining.json")
SEED = c2.SEED
OUTS = ("W", "FM", "SMM", "S_bench", "S_squat", "S_deadlift")


def episodes(flags):
    """Lengths of runs of True."""
    out, k = [], 0
    for f in flags:
        if f:
            k += 1
        elif k:
            out.append(k)
            k = 0
    if k:
        out.append(k)
    return out


def analyse(R, P):
    tr = R["traj"]
    ul = R["u_log"]
    lifts_done = set(P["traits"].lifts_done)
    res = {}
    for j, l in enumerate(fp.LIFTS):
        g0 = [u["g"][j] == 0.0 for u in ul]
        T = tr[:-1, fp.I_T][:, j]
        active = [a and T[d] > 0 for d, a in enumerate(g0)]          # decay acts only on an existing training gain (T > 0)
        ep = episodes(active)
        res[l] = dict(in_repertoire=l in lifts_done, days_g0=int(sum(g0)), days_decay_active=int(sum(active)), episodes=len(ep),
                      episode_days=ep, beta=float(P["model"].beta[j]), decay_applies=bool(P["model"].beta[j] > 0))
    gm0 = [u["gM"] == 0.0 for u in ul]
    whole = [all(u["g"][j] == 0.0 for j in range(3)) and u["gM"] == 0.0 for u in ul]
    res["smm"] = dict(days_gM0=int(sum(gm0)), episodes=episodes(gm0))
    res["whole_training_stop"] = dict(days=int(sum(whole)), episodes=episodes(whole))
    return res


def main():
    sym, beh = fe.r6c_reference()
    symN, behN = fe.r6c_reference(tau_S=None, tau_M=None)
    out = dict(reference=beh.model_label, counterfactual="tau_S = tau_M = None", persons={})
    n = 0
    for i in range(40):
        P, _ = c2.setup(i, sym, beh, n=40)
        PN, _ = c2.setup(i, symN, behN, n=40)
        if P is None or PN is None:
            continue
        n += 1
        if n > 10:
            break
        rec = {}
        for w in ("0", "A", "B"):
            R = fe.simulate_world(P, i, w, sym, beh, SEED, days=fe.DAYS)
            RN = fe.simulate_world(PN, i, w, symN, behN, SEED, days=fe.DAYS)
            rec[w] = dict(analysis=analyse(R, P), effect_of_detraining={k: R["outcomes"][k] - RN["outcomes"][k] for k in OUTS},
                          events_equal=R["events"] == RN["events"])
        out["persons"][str(i)] = rec
        print(i, {w: (rec[w]["analysis"]["whole_training_stop"]["days"], {l: rec[w]["analysis"][l]["days_decay_active"] for l in fp.LIFTS},
                      round(rec[w]["effect_of_detraining"]["S_bench"], 3)) for w in rec})
    agg = collections.defaultdict(list)
    for p in out["persons"].values():
        for w, r in p.items():
            for l in fp.LIFTS:
                a = r["analysis"][l]
                if a["in_repertoire"]:
                    agg[f"{w}|decay_days_in_repertoire"].append(a["days_decay_active"])
                    agg[f"{w}|episodes_in_repertoire"].append(a["episodes"])
                    agg[f"{w}|episode_len"].extend(a["episode_days"])
                    agg[f"{w}|dS_{l}"].append(r["effect_of_detraining"][f"S_{l}"])
                    agg[f"{w}|beta_le_0_in_repertoire"].append(not a["decay_applies"])
            agg[f"{w}|whole_stop_days"].append(r["analysis"]["whole_training_stop"]["days"])
            agg[f"{w}|dSMM"].append(r["effect_of_detraining"]["SMM"])
            agg[f"{w}|events_equal"].append(r["events_equal"])
    out["summary"] = {k: dict(n=len(v), mean=float(np.mean(v)) if v else None, max=float(np.max(v)) if v else None) for k, v in agg.items()}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["summary"], indent=0)[:3000])


if __name__ == "__main__":
    main()
