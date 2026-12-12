"""FG-P5-001b parser: FitGraph AI Guidance (stored Recommendation items) -> structured targets for the behaviour kernel K.

A FitGraph item is either a session plan (`exercises[*].options[recommended]` with weight_kg, reps, reps_max, sets,
rest_seconds) or a text item (frequency / rest_recovery / lifestyle / recording / ...). The parser turns them into the
simulator's item records

    dict(item_id, source_item_id, domain, target_var, direction, magnitude, unit, reference, valid_days, constraints,
         appropriate=None, source="fitgraph_guidance", evidence)

where `reference` is the person's own current value (U_self or the last *recorded* observation; never a latent state).
Rules are deterministic. Anything that cannot be turned into a numeric target is kept in the parse log with a reason
and has no behavioural effect (equivalent to no response for that part); the coverage is reported, never hidden.
Text patterns are Korean (the service answers in Korean) with an English fallback.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np

import behaviour_v2 as bv

# FitGraph taxonomy slug -> simulator exercise slug
FG_TO_SIM = {
    "barbell_bench_press": "barbell_bench_press",
    "back_squat": "barbell_back_squat",
    "deadlift": "barbell_deadlift",
    "incline_dumbbell_press": "incline_dumbbell_press",
    "chest_press_machine": "machine_chest_press",
    "leg_press": "leg_press",
    "romanian_deadlift": "romanian_deadlift",
    "lat_pulldown": "lat_pulldown",
    "seated_cable_row": "seated_cable_row",
    "machine_shoulder_press": "shoulder_press",
    "leg_curl": "leg_curl",
    **{k: k for k in bv.EXTRA_EXERCISES},
}
SIM_TO_FG = {v: k for k, v in FG_TO_SIM.items()}
SIM_TO_FG["leg_extension"] = None

DEFAULT_REPS = 8
DEFAULT_REST_S = 120
MIN_REL_LOAD = 0.01          # smaller relative load changes are treated as "keep" (plate rounding)

_NUM = r"(\d+(?:[.,]\d+)?)"


def observed_reference(store: bv.ObservedStore, now: datetime) -> dict:
    """Reference values from recorded events before `now` (no latent state, no future)."""
    w1 = now - timedelta(days=7)
    sets = store.query("WorkoutSet", now)
    last = {}
    for s in sorted(sets, key=lambda r: r["performed_at"]):
        if s["set_type"] == "working":
            last[s["exercise"]] = dict(weight_kg=s["weight_kg"], reps=s["reps"], rest_seconds=s.get("rest_seconds"))
    sleep = store.query("SleepRecord", now, w1)
    caf = store.query("CaffeineIntake", now, w1)
    meals = store.query("Meal", now, w1)
    days_meal = {m["eaten_at"].date() for m in meals}
    days_caf = {c["consumed_at"].date() for c in caf}
    prot = sum(m.get("protein_g") or 0 for m in meals) / len(days_meal) if meals else None
    body = [b for b in store.query("BodyMeasurement", now) if b.get("weight_kg")]
    bw = max(body, key=lambda b: b["measured_at"])["weight_kg"] if body else None          # R4: last RECORDED weight
    return dict(as_of=now.isoformat(), last_set=last, protein_g_day=prot, weight_kg=bw,
                protein_g_per_kg=(prot / bw) if (prot is not None and bw) else None,
                sleep_h=float(np.mean([s["total_sleep_min"] for s in sleep]) / 60.0) if sleep else None,
                caffeine_mg_day=(sum(c["caffeine_mg"] or 0 for c in caf) / max(1, len(days_caf))) if caf else 0.0,
                kcal_day=(sum(m["energy_kcal"] for m in meals) / len(days_meal)) if meals else None,
                latest_caffeine_h=max((c["consumed_at"].hour + c["consumed_at"].minute / 60 for c in caf), default=None))


def _opt(ex: dict) -> dict:
    key = ex.get("recommended_option") or "recommended"
    for o in ex.get("options") or []:
        if o.get("key") == key:
            return o
    return (ex.get("options") or [{}])[0]


def _num(s: str) -> float:
    return float(s.replace(",", "."))


PARSER_VERSION = "2.0"
# Coverage reasons (per source item): mapped | partial | keep | unmapped_qualitative | unmapped_categorical |
# recording | invalid | conflict | no_counterpart | unmapped_numeric (R4)
PRIORITY = {"next_session": 0, "volume": 1, "load_and_reps": 1, "frequency": 2, "rest_recovery": 3, "lifestyle": 4}


def _item(week, src, k, domain, tv, value, unit, reference, evidence, direction=None, ref_time=None, **kw):
    """Absolute target record (parser v2): `value` is the recommended absolute value in `unit`; `direction` and
    `magnitude` (|value - reference|) are kept for the decision kernel and for reports."""
    if direction is None:
        direction = "increase" if reference is None or value >= reference else "decrease"
    mag = abs(value - reference) if reference is not None else abs(value)
    return dict(item_id=f"w{week}-{src}-{k}", source_item_id=src, domain=domain, target_var=tv, value=float(value),
                direction=direction, magnitude=float(mag), unit=unit, reference=reference, reference_time=ref_time,
                valid_days=7, constraints=kw.get("constraints", {}), appropriate=None, source="fitgraph_guidance",
                parser_version=PARSER_VERSION, evidence=evidence[:200])


def parse_items(items: list[dict], plan_self: bv.WeekPlan, ref: dict, week: int) -> tuple[list[dict], list[dict]]:
    """FitGraph items -> absolute targets. Returns (targets, log). Every source item gets exactly one log row with a
    coverage `reason`; per-field notes are in `fields`. Conflicts (same target_var from two items) keep the item with
    the higher priority (session plan > volume/load > frequency text > recovery > lifestyle) and log the other."""
    out, log = [], []
    ref_time = ref.get("as_of")
    order = sorted(range(len(items or [])), key=lambda i: PRIORITY.get((items[i].get("guidance_type") or items[i].get("type")), 9))
    taken: dict[str, str] = {}
    for i in order:
        it = items[i]
        src = it.get("item_id", "?")
        text = " ".join(str(x) for x in (it.get("title"), it.get("summary")) if x)
        gtype = it.get("guidance_type") or it.get("type")
        fields = []
        if it.get("status") not in (None, "ok"):
            log.append(dict(source_item_id=src, guidance_type=gtype, mapped=0, reason="invalid", fields=[f"item status {it.get('status')}"]))
            continue
        cand = []
        if it.get("exercises"):
            cand, fields = _session_targets(it, plan_self, ref, week, src, text, ref_time)
        else:
            cand, fields = _parse_text(text, gtype, src, week, plan_self, ref, ref_time)
        kept, conflicts = [], []
        for c in cand:
            if c["target_var"] in taken:
                conflicts.append(f"{c['target_var']} already set by {taken[c['target_var']]}")
            else:
                taken[c["target_var"]] = src
                kept.append(c)
        out.extend(kept)
        fields += [f"conflict: {c}" for c in conflicts]
        if kept and not any(f.startswith(("unmapped", "no_counterpart", "conflict")) for f in fields):
            reason = "mapped"
        elif kept:
            reason = "partial"
        elif conflicts:
            reason = "conflict"
        elif gtype == "recording":
            reason = "recording"
        elif fields and all(f.startswith("keep") for f in fields):
            reason = "keep"
        elif any(f.startswith("no_counterpart") for f in fields) and not any(f.startswith("keep") for f in fields):
            reason = "no_counterpart"
        elif any(f.startswith("unmapped_categorical") for f in fields):
            reason = "unmapped_categorical"
        elif any(f.startswith("keep") for f in fields):
            reason = "keep"
        elif any(f.startswith("unmapped:") for f in fields):
            reason = "unmapped_numeric"           # R4: a number the parser has no rule for (logged, not converted)
        else:
            reason = "unmapped_qualitative"
        log.append(dict(source_item_id=src, guidance_type=gtype, mapped=len(kept), reason=reason, fields=fields))
    return out, log


def _session_targets(it, plan_self, ref, week, src, text, ref_time):
    out, fields = [], []
    k = 0
    for ex in it.get("exercises") or []:
        fg = ex.get("exercise")
        sim = FG_TO_SIM.get(fg)
        o = _opt(ex)
        if sim is None:
            fields.append(f"no_counterpart: {fg}")
            continue
        last = ref["last_set"].get(sim)
        w_t = float(o["weight_kg"]) if o.get("weight_kg") is not None else None
        r_t = (int(o["reps"]) + int(o["reps_max"])) / 2.0 if o.get("reps") is not None and o.get("reps_max") else (float(o["reps"]) if o.get("reps") is not None else None)
        rest_t = float(o["rest_seconds"]) if o.get("rest_seconds") is not None else None
        sets_t = int(o["sets"]) if o.get("sets") is not None else None
        if sim in plan_self.sets:
            n0 = len(out)
            s_self = plan_self.sets[sim]
            if sets_t is not None and sets_t != s_self:
                out.append(_item(week, src, k, "sets", f"sets_ex:{sim}", sets_t, "sets/session", s_self, text, ref_time=ref_time)); k += 1
            if w_t is not None:
                w_ref = last["weight_kg"] if last and last.get("weight_kg") else None
                if w_ref is None or abs(w_t / w_ref - 1.0) >= MIN_REL_LOAD:
                    out.append(_item(week, src, k, "load", f"load_abs_ex:{sim}", w_t, "kg", w_ref, text, ref_time=ref_time,
                                     constraints={"reference": "last recorded working load" if w_ref else "no recorded load"})); k += 1
            if r_t is not None:
                r_self = float(plan_self.reps_target.get(sim, DEFAULT_REPS))
                if abs(r_t - r_self) >= 1:
                    out.append(_item(week, src, k, "reps", f"reps_ex:{sim}", r_t, "reps", r_self, text, ref_time=ref_time)); k += 1
            if rest_t is not None:
                r_self = float(plan_self.rest_s.get(sim, DEFAULT_REST_S))
                if abs(rest_t - r_self) >= 15:
                    out.append(_item(week, src, k, "rest", f"rest_ex:{sim}", rest_t, "s", r_self, text, ref_time=ref_time)); k += 1
            if len(out) == n0:
                fields.append(f"keep: {fg} equals the current plan")
        else:
            spec = dict(load_kg=w_t, reps=r_t, rest_s=rest_t)
            out.append(_item(week, src, k, "exercise", f"add_ex:{sim}", sets_t if sets_t else 3, "sets/session", 0, text,
                             direction="increase", ref_time=ref_time, constraints={"spec": spec, "sets_given": sets_t is not None})); k += 1
            if sets_t is None:
                fields.append(f"unmapped: {fg} sets not given (3 used as the add-exercise default)")
    return out, fields


_UPPER = r"(?:이하|미만|이내|까지|넘지|초과하지)"
_LOWER = r"(?:이상|넘게|최소)"


def _bound(t: str, end: int) -> str | None:
    tail = t[end: end + 8]
    if re.search(_UPPER, tail):
        return "upper"
    if re.search(_LOWER, tail):
        return "lower"
    return None


_ISO = r"(?:총\s*)?(?:섭취\s*)?(?:열량|칼로리|에너지)\S{0,2}\s*(?:은|는|을|를)?\s*(?:그대로\s*)?(?:유지|같게|늘리지)|isocaloric|(?:same|unchanged)\s+(?:total\s+)?(?:calories|energy)|without\s+(?:adding|increasing)\s+(?:calories|energy)"
_ADD = r"(?:열량|칼로리|에너지)\S{0,2}\s*(?:이|가|을|를|도)?\s*(?:함께\s*)?(?:늘|증가|추가|더)|(?:calories|energy)\s+(?:will\s+)?(?:also\s+)?(?:increase|rise|added)"


def energy_condition(t: str) -> str | None:
    """R4: energy condition stated in a nutrition text ('isocaloric' / 'additive' / None). Only an explicit statement counts."""
    if re.search(_ISO, t, re.I):
        return "isocaloric"
    if re.search(_ADD, t, re.I):
        return "additive"
    return None


def _parse_text(text: str, gtype: str, src: str, week: int, plan_self: bv.WeekPlan, ref: dict, ref_time) -> tuple[list[dict], list[str]]:
    out, fields = [], []
    k = 0
    t = text
    m = None
    for mm in re.finditer(r"주\s*" + _NUM + r"(?:\s*[-~–]\s*" + _NUM + r")?\s*(?:회|일|번)", t):
        if not re.search(r"휴식|쉬", t[mm.end(): mm.end() + 6]):          # "주 1회 휴식" is a rest day, not a session count
            m = mm
            break
    m = m or re.search(_NUM + r"\s*(?:sessions?|workouts?)\s*(?:per|a)\s*week", t, re.I)
    if m and gtype in ("frequency", "rest_recovery", "volume", "next_session", "lifestyle", None):
        lo = _num(m.group(1))
        hi = _num(m.group(2)) if m.lastindex and m.lastindex >= 2 and m.group(2) else lo
        n_self = len(plan_self.train_days)
        n_t = n_self if lo <= n_self <= hi else (lo if n_self < lo else hi)      # range: move only to the nearest bound
        n_t = int(round(n_t))
        if 1 <= n_t <= 7 and n_t != n_self:
            out.append(_item(week, src, k, "sessions", "sessions_per_week", n_t, "sessions/week", n_self, t, ref_time=ref_time)); k += 1
        elif n_t == n_self:
            fields.append("keep: sessions/week equals the current plan")
    if re.search(r"수면|잠|sleep", t, re.I):
        m = re.search(_NUM + r"(?:\s*[-~–]\s*" + _NUM + r")?\s*(?:시간|h\b|hours?)", t, re.I)
        if m and ref.get("sleep_h") is not None:
            lo = _num(m.group(1))
            hi = _num(m.group(2)) if m.group(2) else lo
            b = _bound(t, m.end())
            cur = ref["sleep_h"]
            if b == "lower" or m.group(2):
                tgt = cur if cur >= lo and (b == "lower" or cur <= hi) else (lo if cur < lo else hi)
            elif b == "upper":
                tgt = min(cur, hi)
            else:
                tgt = lo
            if 4 <= tgt <= 11 and abs(tgt - cur) * 60 >= 10:
                out.append(_item(week, src, k, "sleep", "bedtime", round((tgt - cur) * 60), "min earlier", 0.0, t, ref_time=ref_time,
                                 constraints={"target_sleep_h": tgt, "observed_sleep_h": cur})); k += 1
            elif 4 <= tgt <= 11:
                fields.append("keep: sleep target already met")
        elif re.search(r"규칙|일정|regular", t, re.I):
            fields.append("unmapped_categorical: sleep regularity (no number)")
    if re.search(r"카페인|커피|caffeine|coffee", t, re.I):
        m = re.search(_NUM + r"\s*mg", t, re.I)
        if m and ref.get("caffeine_mg_day") is not None:
            mg = _num(m.group(1))
            b = _bound(t, m.end())
            cur = ref["caffeine_mg_day"]
            tgt = min(cur, mg) if b == "upper" else mg
            if cur > 0 and abs(tgt / cur - 1) >= 0.05:
                out.append(_item(week, src, k, "caffeine", "caffeine_rel", tgt / cur - 1.0, "relative", 0.0, t, ref_time=ref_time,
                                 constraints={"target_mg_day": tgt, "observed_mg_day": cur})); k += 1
            elif cur == 0 and mg == 0:
                fields.append("keep: no caffeine recorded")
            else:
                fields.append("keep: caffeine within the stated amount")
        m = re.search(r"(?:오후\s*)?" + r"(\d{1,2})\s*시\s*(?:이후|부터|이전|전|까지)", t) or re.search(r"after\s*(\d{1,2})\s*(?:pm|p\.m\.)", t, re.I)
        if m:
            h = int(m.group(1))
            if "오후" in m.group(0) or re.search(r"pm|p\.m\.", m.group(0), re.I):
                h = h + 12 if h < 12 else h
            if 10 <= h <= 20:
                cur = ref.get("latest_caffeine_h")
                if cur is not None and cur < h:
                    fields.append("keep: latest caffeine already before the stated hour")
                else:
                    out.append(_item(week, src, k, "caffeine", "caffeine_latest_h", float(h), "clock hour", cur, t, direction="decrease", ref_time=ref_time)); k += 1
        elif not re.search(_NUM + r"\s*mg", t, re.I):
            fields.append("unmapped_categorical: caffeine timing/amount without a number")
    econd = energy_condition(t)
    if re.search(r"단백질|protein", t, re.I):
        pc = {"energy": econd} if econd else {}
        m = re.search(_NUM + r"(?:\s*[-~–]\s*" + _NUM + r")?\s*g\s*/\s*kg", t, re.I)
        mg = re.search(_NUM + r"\s*g(?![a-zA-Z/])(?:\s*/\s*(?:일|day|d))?", t, re.I) if not m else None
        if m:
            g = _num(m.group(1))
            if 0.8 <= g <= 3.0:
                out.append(_item(week, src, k, "energy", "protein_g_per_kg", g, "g/kg", ref.get("protein_g_per_kg"), t, direction="increase",
                                 ref_time=ref_time, constraints=dict(pc, stated="g/kg/day target"))); k += 1
        elif mg:
            # R4: grams per day. A change ('20g 더 / 증가 / 늘려') is added to the recorded daily protein; otherwise the number is
            # the daily amount. Both become a g/kg target with the last RECORDED weight (no latent value).
            g = _num(mg.group(1))
            tail = t[mg.end(): mg.end() + 10]
            change = bool(re.search(r"더|증가|늘|추가|올리|more|increase", tail, re.I))
            bw, cur = ref.get("weight_kg"), ref.get("protein_g_day")
            if not bw or (change and cur is None):
                fields.append("unmapped: protein g/day without a recorded weight or recorded protein")
            elif 5 <= g <= 400:
                tgt_g = (cur + g) if change else g
                out.append(_item(week, src, k, "energy", "protein_g_per_kg", tgt_g / bw, "g/kg", ref.get("protein_g_per_kg"), t,
                                 direction="increase" if (cur is None or tgt_g >= cur) else "decrease", ref_time=ref_time,
                                 constraints=dict(pc, stated=("g/day change" if change else "g/day amount"), stated_g=g, weight_kg=bw))); k += 1
        else:
            fields.append("unmapped_qualitative: protein advice without g/kg")
    m = re.search(_NUM + r"\s*kcal", t, re.I)
    mp = re.search(r"(?:열량|칼로리|섭취\s*에너지|calorie|energy)[^.。]{0,15}?" + _NUM + r"\s*%\s*(?:정도\s*)?(줄|감소|낮|덜|적게|늘|증가|높|더|reduc|decreas|increas|more|less)", t, re.I)
    if mp and not m:
        pct = _num(mp.group(1))
        sgn = -1 if re.match(r"줄|감소|낮|덜|적게|reduc|decreas|less", mp.group(2), re.I) else 1
        if 0 < pct <= 50:
            out.append(_item(week, src, k, "energy", "energy_rel", sgn * pct / 100.0, "relative", 0.0, t, ref_time=ref_time,
                             direction="increase" if sgn > 0 else "decrease", constraints={"stated": "percent change of total energy"})); k += 1
    elif econd == "isocaloric" and not m and not re.search(r"단백질|protein", t, re.I):
        fields.append("keep: total energy maintained")
    if m and ref.get("kcal_day"):
        kc = _num(m.group(1))
        if 800 <= kc <= 6000:
            rel = kc / ref["kcal_day"] - 1
            if abs(rel) >= 0.03:
                out.append(_item(week, src, k, "energy", "energy_rel", rel, "relative", 0.0, t, ref_time=ref_time,
                                 constraints={"target_kcal_day": kc, "observed_kcal_day": ref["kcal_day"]}))
            else:
                fields.append("keep: energy within 3 %")
    if not out and not fields:
        if re.search(r"\d", t):          # R4: a number this parser has no rule for is not converted (load / reps text, ...)
            fields.append("unmapped: number without a parser rule (not converted)")
        else:
            fields.append("unmapped_qualitative: no numeric target")
    return out, fields
