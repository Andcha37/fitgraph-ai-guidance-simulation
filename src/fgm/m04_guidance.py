"""M04 Guidance response K_G (world B only; R6-M).

Input:  B's self plan, B's Analytics evidence (the same function as A), B's observed store, the Guidance provider
        (mock `behaviour_v2.mock_guidance` or an injected function, e.g. FitGraph parser replay), Guidance kernel of
        BehaviourR, CRN streams 'guidD' (decisions) and the existing apply_guidance streams
Output: Guidance items, decisions (D, J, plan_changed), the changed weekly plan; adherence evaluations from records
Code:   `decide`, `evaluate_item`, `_observed`, ABS_UNITS, D_CATS moved from fg_reset_engine (re-exported there);
        behaviour_v2.mock_guidance / apply_guidance unchanged.
No Guidance item or decision exists in worlds 0 and A; no provider is called there. A failing provider raises (no silent 0).
"""
from __future__ import annotations

import collections
from datetime import datetime, timedelta

import numpy as np

import behaviour_v2 as bv
from fgm.m08_observation import _rows, _direct_ex

D_CATS = ("accept", "modify", "reject")
ABS_UNITS = ("sessions/week", "sets/session", "kg", "reps", "s", "g/kg", "clock hour")


def guidance_source(world: str, guidance_fn) -> str:
    return "none" if world == "A" else ("custom" if guidance_fn else "mock_test_only")


def items_for_week(world: str, I: dict, I_mock, store, now, week: int, ps: bv.WeekPlan, tr, crn: bv.CRN, bp, bw: float,
                   guidance_fn=None) -> list:
    """Guidance items of the week: only in world B and only with valid Analytics evidence."""
    if world == "B" and I["status"] == "valid":
        return guidance_fn(I_mock, store, now, week, ps) if guidance_fn else bv.mock_guidance(I_mock, tr, week, crn, bp, bw)
    return []


def decide(item: dict, week: int, crn: bv.CRN, beh) -> dict:
    """D ~ Cat(psi_G); J_D = degree to which the person's own plan moves to the target (J_reject = 0).

    This is the plan, not the behaviour: `plan_changed` says only that the plan moved. Whether and how far the person
    actually did it is evaluated afterwards from the recorded events (`evaluate_item`)."""
    if beh.J_eff_domain is not None:                           # R2 kernel (domain-specific E[J])
        dom = "protein" if item.get("target_var") == "protein_g_per_kg" else item.get("domain")   # R3: protein is its own domain
        probs, Jnr = beh.kernel(dom, week)
        if probs is None:
            return dict(item_id=item["item_id"], D="withheld", J=0.0, plan_changed=False, start_weekday=None, effect_withheld=True)
        D = D_CATS[crn.cat(probs, "guidD", week, item["item_id"])]
        J = 0.0 if D == "reject" else Jnr
        return dict(item_id=item["item_id"], D=D, J=J, plan_changed=J > 0, start_weekday=0 if J > 0 else None)
    D = D_CATS[crn.cat(beh.probs(), "guidD", week, item["item_id"])]
    J = beh.J_of(D)
    return dict(item_id=item["item_id"], D=D, J=J, plan_changed=J > 0, start_weekday=0 if J > 0 else None)


def apply(ps: bv.WeekPlan, items: list, decs: list, tr, crn: bv.CRN, week: int, bw: float) -> tuple[bv.WeekPlan, list]:
    """K_G: the self plan moves towards the accepted / modified targets (J > 0); otherwise the self plan is returned."""
    act = [(it, d) for it, d in zip(items, decs) if d["J"] > 0]
    plan = bv.apply_guidance(ps, [a for a, _ in act], [b for _, b in act], tr, crn, week, bw) if act else ps
    return plan, act


# ------------------------------------------------------------------ R1: adherence from recorded events (D3, D4)
def _observed(store, tv: str, a: datetime, b: datetime, bw_ref: float):
    """Value of a recommendation's target variable in the recorded events of [a, b); None = no record to evaluate."""
    days = (b - a).days
    if tv == "sessions_per_week":
        return float(len(_rows(store, "WorkoutSession", a, b))) * 7.0 / days
    if ":" in tv:                                   # R4: per-exercise targets of the FitGraph parser ('<kind>:<simulator slug>')
        kind, ex = tv.split(":", 1)
        sets = [s for s in _rows(store, "WorkoutSet", a, b) if s["exercise"] == ex and s["set_type"] == "working"]
        by_day = collections.defaultdict(list)
        for s in sets:
            by_day[s["performed_at"].date()].append(s)
        if kind == "add_ex":                        # sets per session of the exercise; not performed = 0 sets
            return float(np.mean([len(v) for v in by_day.values()])) if by_day else 0.0
        if not sets:
            return None
        if kind == "sets_ex":
            return float(np.mean([len(v) for v in by_day.values()]))
        if kind in ("load_ex", "load_abs_ex"):
            first = [min(v, key=lambda s: s["set_index"])["weight_kg"] for v in by_day.values()]
            first = [w for w in first if w]
            return float(np.mean(first)) if first else None
        if kind == "reps_ex":
            return float(np.mean([s["reps"] for s in sets]))
        if kind == "rest_ex":
            r = [s["rest_seconds"] for s in sets if s.get("rest_seconds") is not None]
            return float(np.mean(r)) if r else None
        raise KeyError(tv)
    if tv.startswith("sets_") or tv.startswith("load_"):
        ex = _direct_ex(tv.split("_", 1)[1])
        sets = [s for s in _rows(store, "WorkoutSet", a, b) if s["exercise"] == ex and s["set_type"] == "working"]
        if not sets:
            return None
        by_day = collections.defaultdict(list)
        for s in sets:
            by_day[s["performed_at"].date()].append(s)
        if tv.startswith("sets_"):
            return float(np.mean([len(v) for v in by_day.values()]))
        first = [min(v, key=lambda s: s["set_index"])["weight_kg"] for v in by_day.values()]
        first = [w for w in first if w]
        return float(np.mean(first)) if first else None
    if tv in ("energy_rel", "protein_g_per_kg"):
        meals = _rows(store, "Meal", a, b)
        if not meals:
            return None
        k = "energy_kcal" if tv == "energy_rel" else "protein_g"
        v = sum(m[k] for m in meals) / days
        return v / bw_ref if tv == "protein_g_per_kg" else v
    if tv == "bedtime":
        sl = _rows(store, "SleepRecord", a, b)
        if not sl:
            return None
        clock = [s["sleep_start"].hour * 60 + s["sleep_start"].minute + (1440 if s["sleep_start"].hour < 12 else 0) for s in sl]
        return -float(np.mean(clock))                       # minus clock minutes after the evening's midnight: larger = earlier
    if tv in ("caffeine_latest_h", "caffeine_rel"):
        cf = _rows(store, "CaffeineIntake", a, b)
        if tv == "caffeine_rel":
            return sum(c["caffeine_mg"] or 0 for c in cf) / days
        return max((c["consumed_at"].hour + c["consumed_at"].minute / 60.0 for c in cf), default=None)
    raise KeyError(tv)


A_TOL = 1e-9                                       # tolerance on the adherence boundaries (floating-point rounding only)


def evaluate_item(item: dict, dec: dict, store, week_start: datetime, bw_ref: float) -> dict:
    """Actual adherence of one Guidance item from recorded events (prereg R1 section 2, behaviour).

    y_pre = recorded value in the 7 days before the decision, g = the item's target, y = recorded value in the item's
    7-day window; a = (y - y_pre) / (g - y_pre). reached: y on g's side of y_pre at or beyond g; partial: 0 < a < 1;
    none: a <= 0. A target without a numeric meaning or without records is not_evaluable (never converted to a number)."""
    out = dict(item_id=item["item_id"], D=dec["D"], J=dec["J"], plan_changed=dec["plan_changed"], target_var=item["target_var"])
    tv, sgn, mag = item["target_var"], (1 if item["direction"] == "increase" else -1), item.get("magnitude")
    if not isinstance(mag, (int, float)) or isinstance(mag, bool):
        return dict(out, status="not_evaluable", reason="target magnitude is not numeric")
    try:
        y_pre = _observed(store, tv, week_start - timedelta(days=7), week_start, bw_ref)
        y = _observed(store, tv, week_start, week_start + timedelta(days=int(item.get("valid_days", 7))), bw_ref)
    except KeyError:
        return dict(out, status="not_evaluable", reason=f"target_var {tv} has no recorded counterpart")
    if item.get("value") is not None and item.get("unit") in ABS_UNITS:
        g = float(item["value"])                     # R4: absolute target of the FitGraph parser (never re-read as a change)
    elif tv == "caffeine_latest_h":
        if y_pre is None:
            return dict(out, status="not_evaluable", reason="no caffeine record before the decision")
        g = float(mag)
    elif tv == "bedtime":
        if y_pre is None:
            return dict(out, status="not_evaluable", reason="no sleep record before the decision")
        g = y_pre + sgn * mag
    elif tv == "protein_g_per_kg":
        g = float(mag)
    elif item.get("unit") == "relative":
        g = None if y_pre is None else y_pre * (1 + sgn * mag)
    else:
        g = None if y_pre is None else y_pre + sgn * mag
    if y_pre is None or y is None or g is None:
        return dict(out, status="not_evaluable", reason="no record of the target variable before or in the window", y_pre=y_pre, y=y)
    if g == y_pre:
        return dict(out, status="not_evaluable", reason="target equals the pre-decision value", y_pre=y_pre, y=y, target=g)
    a = (y - y_pre) / (g - y_pre)
    # R6-C final: the category boundaries 0 and 1 are compared with a floating-point tolerance (A_TOL), so a recorded value
    # equal to the target up to summation rounding (e.g. 1.5999999999999999 vs 1.6 g/kg) is 'reached' in the simulator as in
    # the DB re-evaluation. a itself is unchanged; evaluations are records only and feed no decision or state.
    cat = "reached" if a >= 1.0 - A_TOL else ("partial" if a > A_TOL else "none")
    return dict(out, status="evaluated", y_pre=y_pre, target=g, y=y, adherence=a, category=cat,
                accepted_not_done=dec["D"] in ("accept", "modify") and a <= A_TOL, rejected_but_done=dec["D"] == "reject" and a >= 1.0 - A_TOL)


# ------------------------------------------------------------------ R6-C C1 / C2 (docs/fg_reset_001_r6c_prereg.md sections 2, 3)
def _load_item(it: dict):
    """(exercise, kind, value) of a load-type item: kind 'rel' (value = signed relative change), 'abs' (kg) or 'add' (kg of an
    added exercise); None for other items."""
    tv, sgn = it["target_var"], (1 if it["direction"] == "increase" else -1)
    if tv.startswith("load_abs_ex:"):
        return tv.split(":", 1)[1], "abs", float(it["value"])
    if tv.startswith("load_ex:"):
        return tv.split(":", 1)[1], "rel", sgn * float(it["magnitude"])
    if tv.startswith("load_") and ":" not in tv:
        return _direct_ex(tv[5:]), "rel", sgn * float(it["magnitude"])
    if tv.startswith("add_ex:"):
        kg = ((it.get("constraints") or {}).get("spec") or {}).get("load_kg")
        return (tv.split(":", 1)[1], "add", float(kg)) if kg is not None else None
    return None


def fix_loads(plan: bv.WeekPlan, ps: bv.WeekPlan, items: list, decs: list, store, now: datetime, tr, rir_target: int,
              bw0: float) -> bv.WeekPlan:
    """C1: one Guidance load per exercise and week, w* = round_plate((1 - J) w_self + J w_G), held for every working set of the
    week. w_self = the self rule (_next_load) from the last recorded working set before `now`; w_ref = mean first-set load of
    the 7 days before `now` (= the adherence y_pre). The per-session relative / absolute mixing of the existing path is removed
    (load_rel / load_abs come only from Guidance). Each load decision gets a `c1` record (status and the quantities)."""
    from fgm.m05_execution import _next_load
    import strength_eval as se
    out = bv.WeekPlan(**{**plan.__dict__, "load_rel": {}, "load_abs": {}, "load_fixed": {}})
    cand = collections.defaultdict(list)
    for k, (it, d) in enumerate(zip(items, decs)):
        li = _load_item(it)
        if li is None:
            continue
        if d["J"] <= 0:
            d["c1"] = dict(status="not_applied_J0")
            continue
        cand[li[0]].append((0 if li[1] in ("abs", "add") else 1, k, li, d))
    prev_all = store.query("WorkoutSet", now)
    for ex, cs in cand.items():
        cs.sort(key=lambda c: (c[0], c[1]))
        for _, _, _, d in cs[1:]:
            d["c1"] = dict(status="superseded", exercise=ex)
        _, _, (ex, kind, val), d = cs[0]
        meta = bv.ALL_EXERCISES.get(ex)
        if meta is None or meta.get("bodyweight"):
            d["c1"] = dict(status="load_not_applicable", exercise=ex)
            continue
        if kind == "add":
            if ex not in out.sets:                               # the added exercise was not planned this week (n < 1)
                d["c1"] = dict(status="not_added", exercise=ex)
                continue
            out.load_fixed[ex] = se.round_plate(val)
            d["c1"] = dict(status="fixed", exercise=ex, kind=kind, J_load=1.0, w_G=val, w_star=out.load_fixed[ex])
            continue
        prev = [s for s in prev_all if s["exercise"] == ex and s["set_type"] == "working"]
        w_self, why = _next_load(prev[-1] if prev else None, ex, meta, ps, tr, rir_target, bw0)
        w_self = se.round_plate(w_self)
        w_ref = _observed(store, f"load_ex:{ex}", now - timedelta(days=7), now, bw0)
        if kind == "rel":
            if w_ref is None:
                d["c1"] = dict(status="load_basis_missing", exercise=ex, w_self=w_self)
                continue
            w_G = (1.0 + val) * w_ref
        else:
            w_G = val
        J = float(d["J"])
        out.load_fixed[ex] = se.round_plate((1.0 - J) * w_self + J * w_G)
        d["c1"] = dict(status="fixed", exercise=ex, kind=kind, J_load=J, w_self=w_self, self_rule=why, w_ref=w_ref, w_G=w_G,
                       w_star=out.load_fixed[ex])
    return out


def recorded_weight(store, now: datetime, bw0: float) -> tuple[float, str]:
    """C2: latest recorded body weight before `now` (the parser's observed_reference definition); BW0 before the first record."""
    body = [b for b in store.query("BodyMeasurement", now) if b.get("weight_kg")]
    if body:
        return float(max(body, key=lambda b: b["measured_at"])["weight_kg"]), "recorded"
    return float(bw0), "initial"


def protein_basis(plan: bv.WeekPlan, items: list, decs: list, store, now: datetime, bw0: float) -> bv.WeekPlan:
    """C2: the week's g/kg protein target is converted with the recorded weight before the decision; the same weight is the
    basis of the item's adherence evaluation (bw_ref on the decision)."""
    bw, basis = recorded_weight(store, now, bw0)
    for it, d in zip(items, decs):
        if it["target_var"] == "protein_g_per_kg":
            d["bw_ref"], d["bw_basis"] = bw, basis
    if plan.protein_mix is None:
        return plan
    return bv.WeekPlan(**{**plan.__dict__, "protein_bw": bw})
