"""FG-RESET-001-R7 statistical analysis of a run (pilot or main experiment), prepared before any result exists.

  py -3.13 src/fg_r7_stats.py <run> [--eps '{"S_bench": 1.0, "SMM": 0.2, ...}'] [--out <file>]
Input: results/fg_r7/<run>/sim/results.json (written by `.\\r7.ps1 export <run>`). Output: the report JSON (default
results/fg_r7/<run>/sim/stats.json, local). Nothing is generated or imputed: a quantity that the run does not contain
is reported as missing. A run whose reasoner is not 'live' is labelled as an offline (mock / replay) check.

Estimand (R7-1): Delta_ij = Y^B_ij(364) - Y^A_ij(364); tau_j = mean_i Delta_ij over complete pairs. N is the number of
person pairs; weeks are not independent samples. MCSE = s_j / sqrt(N). Required pairs for a 95 % half-width eps_j:
N_j = ceil((1.96 s_j / eps_j)^2), only when the researcher gives eps_j (never chosen here).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = ("S_bench", "S_squat", "S_deadlift", "SMM", "FM", "BF_pct")
SECONDARY = ("W",)
UNITS = dict(S_bench="kg", S_squat="kg", S_deadlift="kg", SMM="kg", FM="kg", BF_pct="%p", W="kg")
FAVOURABLE = dict(S_bench="+", S_squat="+", S_deadlift="+", SMM="+", FM="-", BF_pct="-", W="no value judgement")
TIMES = ("w4", "w12", "w26", "w52")
QS = (0.05, 0.25, 0.5, 0.75, 0.95)
BEHAVIOUR = ("sessions", "V_bench", "V_squat", "V_deadlift", "protein_g_per_kg_7d", "EI_kcal", "sleep_h")


def _y(o: dict, k: str):
    if o is None:
        return None
    if k == "BF_pct":
        return 100.0 * o["FM"] / o["W"]
    return o.get(k)


ORDER = ("d0", "w4", "w12", "w26", "w52")


def _end(d: dict, w: str):
    """Outcome at the end of the run: day 364 (w52) for a full year, else the latest recorded time point."""
    o = d[w]["outcomes"]
    k = next((k for k in reversed(ORDER) if o.get(k)), None)
    return o[k] if k and k != "d0" else None


def endpoint_of(complete) -> str | None:
    ks = {next((k for k in reversed(ORDER) if d[w]["outcomes"].get(k)), None) for _, d in complete for w in ("A", "B")}
    return ks.pop() if len(ks) == 1 else ("mixed: " + ",".join(sorted(str(k) for k in ks)) if ks else None)


def describe(v) -> dict:
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    n = len(v)
    if n == 0:
        return dict(n=0)
    sd = float(v.std(ddof=1)) if n > 1 else None
    mcse = sd / math.sqrt(n) if sd is not None else None
    return dict(n=n, mean=float(v.mean()), sd=sd, mcse=mcse,
                mc_interval_95=[float(v.mean()) - 1.96 * mcse, float(v.mean()) + 1.96 * mcse] if mcse is not None else None,
                quantiles={str(q): float(np.quantile(v, q)) for q in QS}, min=float(v.min()), max=float(v.max()),
                share_pos=float((v > 0).mean()), share_zero=float((v == 0).mean()), share_neg=float((v < 0).mean()))


def required_n(sd: float | None, eps: float | None):
    if sd is None or eps is None or eps <= 0:
        return None
    return int(math.ceil((1.96 * sd / eps) ** 2))


def _pairs(res: dict):
    complete, incomplete = [], []
    for p, d in res["persons"].items():
        if "A" in d and "B" in d and d["A"]["status"] == "completed" and d["B"]["status"] == "completed":
            complete.append((p, d))
        else:
            incomplete.append(dict(person=p, worlds={w: d[w]["status"] for w in d if w in ("A", "B")},
                                   failure={w: d[w]["diag"].get("failure") for w in d if w in ("A", "B")}))
    return complete, incomplete


def groups_of(d: dict, s0_bench_tertiles, bf0_tertiles) -> dict:
    """Pre-specified initial-condition groups (exploratory; group sizes reported)."""
    tr = d["A"]["traits"]
    o = d["A"]["outcomes"]["d0"]
    age = tr["age"]
    band = "18-29" if age < 30 else "30-39" if age < 40 else "40-49" if age < 50 else "50-64"
    sex = {1: "M", 2: "F", "1": "M", "2": "F"}.get(tr["sex"], str(tr["sex"]))
    n0 = tr["n0"]
    freq = "1-2" if n0 <= 2 else "3" if n0 == 3 else "4+"
    def tert(x, cuts):
        return None if cuts is None else ("T1" if x <= cuts[0] else "T2" if x <= cuts[1] else "T3")
    return dict(sex=sex, age_band=band, initial_frequency=freq, initial_bench_tertile=tert(o["S_bench"], s0_bench_tertiles),
                initial_bf_tertile=tert(_y(o, "BF_pct"), bf0_tertiles))


def analyse(res: dict, eps: dict | None = None) -> dict:
    man = res["run"]
    live = man.get("reasoner") == "live"
    complete, incomplete = _pairs(res)
    N = len(complete)
    out = dict(run=man["run_id"], reasoner=man.get("reasoner"),
               label=("LIVE: Claude Code chat-session reasoner" if live else
                      "OFFLINE (mock / replay reasoner): technical check only, NOT an LLM result"),
               pairs_complete=N, pairs_incomplete=incomplete, denominator="complete pairs (failures listed, never dropped silently)",
               estimand="Delta_ij = Y_B(end) - Y_A(end) per person pair; tau_j = mean (end = day 364 in a full run)",
               endpoint=endpoint_of(complete), outcomes={})
    eps = eps or {}
    for k in PRIMARY + SECONDARY:
        row = dict(unit=UNITS[k], favourable_direction=FAVOURABLE[k], role="primary" if k in PRIMARY else "secondary")
        for w in ("A", "B"):
            y0 = [_y(d[w]["outcomes"]["d0"], k) for _, d in complete]
            y1 = [_y(_end(d, w), k) for _, d in complete]
            row[w] = dict(initial=describe(y0), final=describe(y1),
                          change=describe([b - a for a, b in zip(y0, y1) if a is not None and b is not None]))
        delta = [(_y(_end(d, "B"), k) - _y(_end(d, "A"), k)) for _, d in complete
                 if _end(d, "B") and _end(d, "A")]
        row["delta_B_minus_A"] = describe(delta)
        row["delta_by_time"] = {t: describe([_y(d["B"]["outcomes"].get(t), k) - _y(d["A"]["outcomes"].get(t), k) for _, d in complete
                                             if d["B"]["outcomes"].get(t) and d["A"]["outcomes"].get(t)]) for t in TIMES}
        sd = row["delta_B_minus_A"].get("sd")
        row["required_pairs"] = dict(eps=eps.get(k), N=required_n(sd, eps.get(k)),
                                     note=None if eps.get(k) else "eps not given by the researcher: N not computed")
        out["outcomes"][k] = row
    out["required_pairs_max"] = max((r["required_pairs"]["N"] for r in out["outcomes"].values() if r["required_pairs"]["N"]), default=None)
    # weekly trajectories (mean per week and the mean paired difference)
    weekly = {}
    for k in PRIMARY + SECONDARY:
        series = []
        nweeks = min((len(d["A"]["weekly"]) for _, d in complete), default=0)
        for i in range(nweeks):
            a = [_y(d["A"]["weekly"][i], k) for _, d in complete]
            b = [_y(d["B"]["weekly"][i], k) for _, d in complete]
            dd = [y - x for x, y in zip(a, b) if x is not None and y is not None]
            series.append(dict(week=i, A=float(np.mean(a)) if a else None, B=float(np.mean(b)) if b else None,
                               delta_mean=float(np.mean(dd)) if dd else None,
                               delta_mcse=float(np.std(dd, ddof=1) / math.sqrt(len(dd))) if len(dd) > 1 else None))
        weekly[k] = series
    out["weekly"] = weekly
    # heterogeneity by pre-specified initial conditions
    if complete:
        s0 = [d["A"]["outcomes"]["d0"]["S_bench"] for _, d in complete]
        bf0 = [_y(d["A"]["outcomes"]["d0"], "BF_pct") for _, d in complete]
        sc = list(np.quantile(s0, [1 / 3, 2 / 3])) if N >= 3 else None
        bc = list(np.quantile(bf0, [1 / 3, 2 / 3])) if N >= 3 else None
        het = {}
        for _, d in complete:
            g = groups_of(d, sc, bc)
            for gk, gv in g.items():
                if gv is None:
                    continue
                for k in PRIMARY + SECONDARY:
                    het.setdefault(gk, {}).setdefault(gv, {}).setdefault(k, []).append(
                        _y(_end(d, "B"), k) - _y(_end(d, "A"), k))
        out["heterogeneity"] = {gk: {gv: {k: describe(v) for k, v in m.items()} for gv, m in sorted(gs.items())} for gk, gs in het.items()}
        out["heterogeneity_note"] = "exploratory; small groups are unstable; no multiplicity correction applied"
    # behaviour paths, recommendations, adherence, links
    def wmean(d, w, k):
        v = [x.get(k) for x in d[w]["weekly"] if x.get(k) is not None]
        return float(np.mean(v)) if v else None

    beh = {}
    for k in BEHAVIOUR:
        for w in ("A", "B"):
            beh.setdefault(k, {})[w] = describe([wmean(d, w, k) for _, d in complete])
        beh[k]["delta"] = describe([wmean(d, "B", k) - wmean(d, "A", k) for _, d in complete
                                    if wmean(d, "A", k) is not None and wmean(d, "B", k) is not None])
    out["behaviour"] = beh
    dec, cat = {}, {}
    for _, d in complete:
        for x in d["B"]["decisions"]:
            dec.setdefault(x["target_var"].split(":")[0], {}).setdefault(x["D"], 0)
            dec[x["target_var"].split(":")[0]][x["D"]] += 1
        for e in d["B"]["item_evaluations"]:
            key = e.get("category") or e.get("status")
            cat.setdefault(e["target_var"].split(":")[0], {}).setdefault(key, 0)
            cat[e["target_var"].split(":")[0]][key] += 1
    out["recommendations"] = dict(decisions_by_target=dec, adherence_by_target=cat,
                                  note="decisions = accept / modify / reject of the frozen M04 kernel; adherence from records")
    links = {}
    for b in BEHAVIOUR:
        ok = [(p, d) for p, d in complete if wmean(d, "A", b) is not None and wmean(d, "B", b) is not None]
        db_ = [wmean(d, "B", b) - wmean(d, "A", b) for _, d in ok]
        for k in PRIMARY:
            dy = [_y(_end(d, "B"), k) - _y(_end(d, "A"), k) for _, d in ok]
            if len(ok) >= 3 and np.std(db_) > 0 and np.std(dy) > 0:
                links.setdefault(b, {})[k] = float(np.corrcoef(db_, dy)[0, 1])
    out["behaviour_outcome_links"] = dict(pearson_r=links, note="descriptive association across pairs; not a mediation estimate")
    # reasoning throughput and quality
    inf = [i for _, d in complete for w in ("A", "B") for i in d[w].get("inference") or []]
    secs = [i["seconds_open_to_close"] for i in inf if i.get("seconds_open_to_close") is not None]
    out["reasoning"] = dict(requests=len(inf), accepted=sum(1 for i in inf if i.get("accepted")),
                            failed=sum(1 for i in inf if i.get("accepted") is False), revised=sum(1 for i in inf if i.get("revised")),
                            invalid_answers=sum(i.get("invalid") or 0 for i in inf),
                            tool_calls_mean=float(np.mean([i.get("tool_calls") or 0 for i in inf])) if inf else None,
                            seconds_median=float(np.median(secs)) if secs else None,
                            seconds_p90=float(np.quantile(secs, 0.9)) if secs else None,
                            by_phase={ph: sum(1 for i in inf if i.get("phase") == ph) for ph in ("analytics", "guidance")})
    return out


def main(argv):
    run = argv[0]
    kw = dict(zip(argv[1::2], argv[2::2]))
    path = os.path.join(ROOT, "results", "fg_r7", run, "sim", "results.json")
    res = json.load(open(path, encoding="utf-8"))
    eps = json.loads(kw["--eps"]) if "--eps" in kw else None
    out = analyse(res, eps)
    dest = kw.get("--out") or os.path.join(ROOT, "results", "fg_r7", run, "sim", "stats.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(dict(written=dest, label=out["label"], pairs=out["pairs_complete"]), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
