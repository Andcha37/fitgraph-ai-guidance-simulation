"""FG-P3-006 (14.3, C6-P): PAL setup audit on a large synthetic sample (setup only, no simulation).

For N demo persons: setup-failure share (habitual exercise energy > PAL_total), PAL_total distribution, both PAL_base
definitions, and the habitual exercise energy with n0 (executed, KNHANES question) vs E[executed | C] = n_plan x p_exec.
Old = Kim 2017 by sex with clip; new = Han 2023 by age x sex with inverse-CDF truncation (+ MET60 for 60-64 y).
Output: results/p5_003/pal_audit.json (local). Synthetic fixture persons only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import behaviour_v2 as bv  # noqa: E402
import p3_005_params as pp  # noqa: E402
import pilot_engine as pe  # noqa: E402
from physiology_hall import KCAL, HallParams, mifflin_rmr_kcal  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def audit(n: int = 2000, seed: int = 20261208) -> dict:
    pop = pe.demo_population(n, seed)
    hp = HallParams()
    out = {}
    for name, (pal_src, trunc, older) in dict(old=("kim2017", "clip", False), new=("han2023", "truncnorm", True)).items():
        bp = bv.params_for("mid", met_older=older)
        rows = []
        for i in range(len(pop)):
            row = pop.iloc[i].to_dict()
            crn = bv.CRN(seed, i)
            tr = bv.make_traits(row, crn, bp)
            if tr.composition_status == "composition_missing":
                continue
            BW = float(row["HE_wt"])
            rmr = mifflin_rmr_kcal(tr.sex == "M", BW, tr.height_cm, tr.age) * KCAL
            z = crn.z("trait", "pal")
            pal = pp.pal_total(tr.sex, z) if pal_src == "kim2017" else pp.pal_total_v2(tr.sex, tr.age, z, pal_src, trunc)
            n_sets, mins, met, code = pe.reference_session(tr, bp, crn)
            E_sess = pp.session_energy_kj_age(code, met, BW, mins, tr.age, bp.met_replaced, older)
            for basis, freq in (("n0", tr.n0), ("E_exec", min(7.0, tr.n_plan_mean) * tr.p_exec)):
                E_ref = freq * E_sess / 7.0
                pb_eff = pal - E_ref / ((1 - hp.beta_TEF) * rmr)
                pb_phys = pal - E_ref / rmr
                rows.append(dict(basis=basis, age=tr.age, sex=tr.sex, pal=pal, freq=freq, E_ref=E_ref, pal_base_hall_eff=pb_eff,
                                 pal_base_physical=pb_phys, fail=pb_eff < 1.0 / (1.0 - hp.beta_TEF), at_bound=abs(abs((pal - pp.PAL_DLW[tr.sex][0]) / pp.PAL_DLW[tr.sex][1]) - 3.0) < 1e-9 if pal_src == "kim2017" else False))
        d = pd.DataFrame(rows)
        res = {}
        for basis, g in d.groupby("basis"):
            res[basis] = dict(n=int(len(g)), setup_failure_share=float(g.fail.mean()), n_fail=int(g.fail.sum()),
                              pal_mean=float(g.pal.mean()), pal_sd=float(g.pal.std()), pal_at_clip_bound=int(g.at_bound.sum()),
                              freq_mean=float(g.freq.mean()), E_ref_kJ_mean=float(g.E_ref.mean()),
                              pal_base_hall_eff_mean=float(g.pal_base_hall_eff.mean()), pal_base_physical_mean=float(g.pal_base_physical.mean()),
                              fail_by_agegroup={str(k): float(v) for k, v in g.groupby(pd.cut(g.age, [17, 39, 59, 64]), observed=False).fail.mean().round(4).items()})
        dd = d.pivot_table(index=d.groupby("basis").cumcount(), columns="basis", values="freq")
        res["E_exec_minus_n0_mean"] = float((dd["E_exec"] - dd["n0"]).mean())
        out[name] = res
    return out


if __name__ == "__main__":
    r = audit(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
    os.makedirs(os.path.join(ROOT, "results", "p5_003"), exist_ok=True)
    json.dump(r, open(os.path.join(ROOT, "results", "p5_003", "pal_audit.json"), "w"), indent=1, default=str)
    print(json.dumps(r, indent=1, default=str))
