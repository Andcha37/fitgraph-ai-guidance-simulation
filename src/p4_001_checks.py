"""Runs pre-registered checks B1-B5 and E1-E3 (docs/validation_p3_002_prereg.md). Artificial persons only."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import behaviour_joint as bj
import strength_eval as se

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "p4_001")
P = bj.BehaviourParams()


def b1():
    rng = np.random.default_rng(0)
    worst = 0.0
    minp = 1.0
    for _ in range(10_000):
        pp = replace(P, p_resp=tuple(rng.dirichlet([1, 1, 1, 1])[:3]), resp_hab=rng.uniform(0, 0.1))
        pr = bj.response_probs(pp, int(rng.integers(0, 200)))
        mp = bj.meal_probs(pp, rng.normal(0, 1))
        worst = max(worst, abs(pr.sum() - 1), abs(mp.sum() - 1))
        minp = min(minp, pr.min(), mp.min())
    return dict(max_sum_error=worst, min_prob=minp, passed=worst < 1e-12 and minp >= 0)


def b2():
    days, t = 84, 40
    s = bj.PersonStreams.make(7, 1, days)
    plan = bj.weekly_plan(days, 3)
    r1 = bj.simulate_person(s, days, plan, world="B")
    s2 = bj.PersonStreams.make(7, 1, days)
    rng = np.random.default_rng(99)
    for k in s2.U:
        s2.U[k][t + 1:] = rng.random(s2.U[k][t + 1:].shape)
    plan2 = plan.copy()
    plan2[t + 1:] = 1 - plan2[t + 1:]
    r2 = bj.simulate_person(s2, days, plan2, world="B")
    same = all(r1[k][:t + 1] == r2[k][:t + 1] for k in r1)
    return dict(day_t=t, decisions_up_to_t_identical=same, passed=same)


def b3(n=200, days=84):
    ok_streams = ok_off = True
    diff_on = 0
    for i in range(n):
        sa = bj.PersonStreams.make(11, i, days)
        sb = bj.PersonStreams.make(11, i, days)
        for k in ("base", "analytics"):
            ok_streams &= np.array_equal(sa.U[k], sb.U[k])
        plan = bj.weekly_plan(days, 3)
        ra = bj.simulate_person(sa, days, plan, world="A")
        rb_off = bj.simulate_person(sb, days, plan, world="B", guidance_on=False)
        ok_off &= all(ra[k] == rb_off[k] for k in ra)
        rb = bj.simulate_person(bj.PersonStreams.make(11, i, days), days, plan, world="B")
        diff_on += sum(rb["trained"]) - sum(ra["trained"])
    return dict(base_and_analytics_streams_identical=bool(ok_streams), B_off_equals_A=bool(ok_off),
                mean_extra_sessions_B_on=diff_on / n, passed=bool(ok_streams and ok_off))


def b4(n=2000, days=21):
    cnt = dict.fromkeys(bj.RESPONSES, 0)
    for i in range(n):
        r = bj.simulate_person(bj.PersonStreams.make(23, i, days), days, np.ones(days, int), world="B")
        for x in r["response"]:
            cnt[x] += 1
    tot = sum(cnt.values())
    target = dict(accept=0.275, later=0.448, other=0.102, none=0.175)
    out = {}
    ok = True
    for k, v in cnt.items():
        ph = v / tot
        se_ = np.sqrt(target[k] * (1 - target[k]) / tot)
        out[k] = dict(sim=ph, target=target[k], z=(ph - target[k]) / se_)
        ok &= abs(out[k]["z"]) < 3
    return dict(n_responses=tot, shares=out, passed=bool(ok))


def b5(n=2000, days=84):
    sl = np.zeros((n, days))
    for i in range(n):
        r = bj.simulate_person(bj.PersonStreams.make(31, i, days), days, np.zeros(days, int), world="A",
                               start_weekday=0)
        sl[i] = r["sleep_h"]
    wk = np.array([1 if t % 7 >= 5 else 0 for t in range(days)])
    sl = sl - P.sleep_weekend * wk
    pm = sl.mean(1)
    dev = sl - pm[:, None]
    within_var = dev.var(ddof=1, axis=1).mean()
    # between variance corrected for the sampling variance of the person mean under AR(1)
    phi_hat = float(np.sum(dev[:, 1:] * dev[:, :-1]) / np.sum(dev[:, :-1] ** 2))
    phi_hat = phi_hat + (1 + 3 * phi_hat) / days  # first-order small-sample bias correction (Kendall)
    k = np.arange(1, days)
    var_mean_factor = (1 + 2 * np.sum((1 - k / days) * phi_hat ** k)) / days
    sw = float(np.sqrt(within_var / (1 - var_mean_factor)))
    sb = float(np.sqrt(max(0.0, pm.var(ddof=1) - sw ** 2 * var_mean_factor)))
    rel = dict(sd_between=abs(sb - P.sleep_sd_between) / P.sleep_sd_between,
               sd_within=abs(sw - P.sleep_sd_within) / P.sleep_sd_within,
               phi=abs(phi_hat - P.sleep_phi) / P.sleep_phi)
    return dict(est=dict(sd_between=sb, sd_within=sw, phi=phi_hat),
                true=dict(sd_between=P.sleep_sd_between, sd_within=P.sleep_sd_within, phi=P.sleep_phi),
                rel_err=rel, passed=max(rel.values()) < 0.10)


def e1():
    hist = dict(standard=[(0, 100.0)], s03=[(80, 104.0)])
    a = se.standardized_test(110.0, 0.0, "squat", hist, "M", 80.0, 91)
    b = se.standardized_test(140.0, 0.0, "squat", hist, "M", 80.0, 91)
    first_a, first_b = a["attempts"][0][0], b["attempts"][0][0]
    return dict(first_load_latent110=first_a, first_load_latent140=first_b, passed=first_a == first_b)


def e2():
    t = se.standardized_test(100.0, 0.0, "bench", dict(), "M", 80.0, 0)
    s = se.s03_week([dict(set_type="working", weight_kg=60, reps=12)])
    rec = se.outcome_record(100.0, t, s)
    keys = {"latent_S", "standard_e1RM", "s03_e1RM"}
    return dict(record=rec, passed=keys <= set(rec) and rec["s03_e1RM"] is None and rec["latent_S"] == 100.0
                and rec["standard_e1RM"] != rec["latent_S"])


def e3():
    s = se.s03_week([dict(set_type="working", weight_kg=60, reps=12), dict(set_type="warmup", weight_kg=40, reps=5)])
    return dict(result=s, passed=s["s03_e1RM"] is None and s["reason"] == "reps_gt_10")


def main():
    os.makedirs(OUT, exist_ok=True)
    res = dict(B1=b1(), B2=b2(), B3=b3(), B4=b4(), B5=b5(), E1=e1(), E2=e2(), E3=e3())
    json.dump(res, open(os.path.join(OUT, "checks.json"), "w"), indent=2, default=float)
    for k, v in res.items():
        print(k, "PASS" if v["passed"] else "FAIL", {kk: vv for kk, vv in v.items() if kk != "passed"})
    return 0 if all(v["passed"] for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
