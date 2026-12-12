"""FG-P4-005 B2: re-fit of the HeartSteps V1 micro-randomised walking-suggestion effect and its decline over study days
(Klasnja et al. 2019 Ann Behav Med 53:573; data CC BY 4.0, github.com/klasnja/HeartStepsV1, local copy only).

y = log(steps in the 30 min after the decision + 0.5); x: log(steps in the 30 min before + 0.5), study day, walking-suggestion
indicator A (sent active), A x day. OLS with person-clustered SE (independence working model, as the paper's centred GEE
reduces to it for the A coefficients when A is randomised with constant probability). Decisions: available and randomised (send recorded True/False; is.randomized marks sent rows only).
Also: distribution of the explicit user response to sent suggestions (good / bad / no response / snooze)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "external", "heartsteps_v1")


def build() -> pd.DataFrame:
    s = pd.read_csv(os.path.join(D, "suggestions.csv"), low_memory=False)
    j = pd.read_csv(os.path.join(D, "jbsteps.csv"), usecols=["user.index", "steps.utime", "steps"])
    s["t"] = pd.to_datetime(s["sugg.decision.utime"], errors="coerce")
    j["t"] = pd.to_datetime(j["steps.utime"], errors="coerce")
    s = s[s["avail"].astype(str) == "True"].dropna(subset=["t"])
    s = s[s["send"].astype(str).isin(["True", "False"])].copy()          # randomised decisions (sent or not sent)
    rows = []
    for u, g in s.groupby("user.index"):
        jj = j[j["user.index"] == u].sort_values("t")
        tt = jj["t"].values.astype("datetime64[s]").astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(jj["steps"].values)])
        t0 = g["t"].min().normalize()
        for _, r in g.iterrows():
            td = np.datetime64(r["t"].to_datetime64(), "s").astype(np.int64)
            a, b, c = np.searchsorted(tt, [td - 1800, td, td + 1800])
            rows.append(dict(user=u, day=int((r["t"].normalize() - t0).days), y=float(cs[c] - cs[b]), prev=float(cs[b] - cs[a]),
                             A=1.0 if str(r["send.active"]) == "True" else 0.0, S=1.0 if str(r["send.sedentary"]) == "True" else 0.0,
                             response=r["response"] if isinstance(r["response"], str) else None))
    d = pd.DataFrame(rows)
    d["ly"], d["lprev"] = np.log(d.y + 0.5), np.log(d.prev + 0.5)
    return d


def fit(d: pd.DataFrame) -> dict:
    m = smf.ols("ly ~ lprev + day + A + A:day + S", data=d).fit(cov_type="cluster", cov_kwds=dict(groups=d.user))
    b0, b1 = float(m.params["A"]), float(m.params["A:day"])
    se0, se1 = float(m.bse["A"]), float(m.bse["A:day"])
    m_avg = smf.ols("ly ~ lprev + day + A + S", data=d).fit(cov_type="cluster", cov_kwds=dict(groups=d.user))
    per_day = float(d.groupby(["user", "day"]).size().mean())
    sent_per_day = float(d.assign(sent=d.A + d.S).groupby(["user", "day"]).sent.sum().mean())
    day_zero = -b0 / b1 if b1 < 0 else None
    n_half_items = (-b0 / (2 * b1)) * sent_per_day if b1 < 0 else None
    resp = d[(d.A + d.S) > 0].response.value_counts(dropna=False).to_dict()
    return dict(n_decisions=int(len(d)), n_users=int(d.user.nunique()), days_max=int(d.day.max()),
                walking_day0=dict(coef=b0, se=se0, ratio=float(np.exp(b0)), ci=(float(np.exp(b0 - 1.96 * se0)), float(np.exp(b0 + 1.96 * se0)))),
                walking_x_day=dict(coef=b1, se=se1, ci=(b1 - 1.96 * se1, b1 + 1.96 * se1), ci_excludes_0=bool((b1 - 1.96 * se1) * (b1 + 1.96 * se1) > 0)),
                walking_average=dict(coef=float(m_avg.params["A"]), ratio=float(np.exp(m_avg.params["A"])), se=float(m_avg.bse["A"])),
                decisions_per_day=per_day, suggestions_sent_per_day=sent_per_day, effect_zero_day=day_zero,
                n_items_to_half_effect=n_half_items, h_per_item=float(np.log(2) / n_half_items) if n_half_items else None,
                response_counts={str(k): int(v) for k, v in resp.items()},
                published=dict(walking_ratio=1.24, ci=(1.04, 1.47), day1_ratio=2.07, trend_per_day=0.97))


def main() -> int:
    d = build()
    r = fit(d)
    print(json.dumps(r, indent=1, default=float))
    out = os.path.join(ROOT, "calibration", "p4_005_heartsteps.json")
    json.dump(r, open(out, "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
