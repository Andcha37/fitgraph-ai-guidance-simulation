"""FG-RESET-001-R7: request / response contract between the Python simulator and the Claude Code chat session (Sonnet).

The chat session itself is the reasoner. Python never calls a model: it prepares a request, executes the tool calls
the session asks for (the real FitGraph agent tools), validates the submitted answer and only then consumes it once.
This module is pure (no FitGraph import) so the contract can be tested with the research interpreter.

Weekly policy (pre-registered, docs/fg_reset_001_r7_prelaunch.md):
  - every Monday 00:00 (user time zone) of weeks 1..W-1 each world asks the same analysis question (ANALYSIS_QUESTION);
    week 0 has no record in either world and is not sent (no inference; the frozen M03/M04 contract: no evidence)
  - world B additionally has a guidance phase in the same agent session (same evidence ids), only when the week's
    Analytics evidence is valid (frozen M04 gate)
  - the answer schema, instructions, tools, limits and checks are those of the FitGraph agent (agent-3.0); the research
    adds the `research` block below (self-monitoring values shown, structured guidance targets)
"""
from __future__ import annotations

import hashlib
import json
import math
import re

SCHEMA = "fg_r7.v1"
PROMPT_VERSION = "r7-prelaunch-1"
ANALYSIS_QUESTION = "지금까지의 내 운동·생활 기록을 분석해서, 이번 주에 내가 알아야 할 점을 알려주세요."
LANES = ("L1", "L2")
MAX_INVALID = 3                     # envelope / schema errors tolerated per request before it fails
SNAPSHOT_TOOL = "fitgraph_analytics"
SNAPSHOT_ID = "a1"
REASONING_PREFIXES = ("x", "q", "k", "s")     # ontology, SPARQL, KG extension, scenario evidence
TOL_SIGNAL = 0.005

RESEARCH_ADDENDUM = """Research run (FG-RESET-001-R7). You are the FitGraph analyst for ONE request at a time.
- Use only this request's evidence: the tools (via the command in `how_to_call_tools`) and the evidence listed in
  the request. Do not use anything you saw in other requests, other folders or earlier conversations.
- Evidence a1 is the FitGraph Analytics page (computed by the service, not by you). You may cite it.
- Reason with the ontology and the knowledge graph: an `answered` analysis must cite at least one evidence id from
  explore_ontology (x..), sparql_query (q..), extend_kg (k..) or run_scenario (s..), not only a1.
- Same rules as the service: every number you state about the data must appear in a tool output; no causal claim;
  cite existing evidence ids; insufficient data is reported as such (never as a zero effect).
- Add the `research` block (schema in `research_schema`). It must say the same as your natural-language text.
  Analytics: `self_monitoring` = the weekly sessions (mean of the last complete weeks) and the 7-day sleep mean that
  your answer shows the user, copied from a1 (null when your answer does not show it). Guidance: `targets` = one
  entry per quantitative target of your guidance items, with the observed reference you used (value, time, evidence).
- You never decide acceptance probabilities, adherence or physiology. Write the answer JSON to a file and submit it."""

TARGET_KINDS = {
    # kind: (unit, tolerance, exercise_required)
    "sets": ("sets/session", 0.0, True),
    "load_kg": ("kg", 0.05, True),
    "reps": ("reps", 0.5, True),
    "rest_s": ("s", 1.0, True),
    "sessions_per_week": ("sessions/week", 0.0, False),
    "sleep_h": ("h", 0.05, False),
    "caffeine_mg_day": ("mg/day", 1.0, False),
    "caffeine_latest_h": ("clock hour", 0.01, False),
    "protein_g_per_kg": ("g/kg/day", 0.01, False),
    "energy_kcal_day": ("kcal/day", 1.0, False),
    "energy_pct": ("%", 0.1, False),
}
EXERCISE_FIELDS = {"sets": "sets", "load_kg": "weight_kg", "reps": "reps", "rest_s": "rest_seconds"}

_NSTR = {"type": ["string", "null"]}
_NUMN = {"type": ["number", "null"]}
RESEARCH_SCHEMA_ANALYTICS = {
    "type": "object", "required": ["request_id", "input_hash", "phase", "week", "evidence_cutoff", "self_monitoring"],
    "properties": {
        "request_id": {"type": "string"}, "input_hash": {"type": "string"}, "phase": {"const": "analytics"},
        "week": {"type": "integer"}, "evidence_cutoff": {"type": "string"}, "model_self_report": _NSTR,
        "self_monitoring": {"type": "object", "required": ["sessions_per_week_4wk", "sleep_mean_h_7d", "evidence"],
                            "properties": {"sessions_per_week_4wk": _NUMN, "sleep_mean_h_7d": _NUMN,
                                           "evidence": {"type": "array", "items": {"type": "string"}}}},
    },
}
RESEARCH_SCHEMA_GUIDANCE = {
    "type": "object", "required": ["request_id", "input_hash", "phase", "week", "evidence_cutoff", "targets"],
    "properties": {
        "request_id": {"type": "string"}, "input_hash": {"type": "string"}, "phase": {"const": "guidance"},
        "week": {"type": "integer"}, "evidence_cutoff": {"type": "string"}, "model_self_report": _NSTR,
        "targets": {"type": "array", "items": {
            "type": "object",
            "required": ["guidance_item", "kind", "exercise", "direction", "value", "value_max", "unit", "reference",
                         "valid_days", "constraints", "evidence"],
            "properties": {
                "guidance_item": {"type": "integer"}, "kind": {"enum": sorted(TARGET_KINDS)}, "exercise": _NSTR,
                "direction": {"enum": ["increase", "decrease", "keep"]}, "value": {"type": "number"},
                "value_max": _NUMN, "unit": {"type": "string"},
                "reference": {"type": ["object", "null"], "required": ["value", "observed_at", "evidence"],
                              "properties": {"value": {"type": "number"}, "observed_at": {"type": "string"},
                                             "evidence": {"type": "string"}}},
                "valid_days": {"const": 7}, "constraints": {"type": "array", "items": {"type": "string"}},
                "evidence": {"type": "array", "items": {"type": "string"}}}}},
    },
}

# ------------------------------------------------------------------ compact answer format (researcher decision 2026-12-11)
# The simulated person never reads text: the frozen M03 takes the service-computed Insight and the frozen M04 takes
# parser items. So the reasoner submits only short structured fields; Python renders the service's answer / guidance
# objects with a FIXED Korean template (deterministic, no model) and the unchanged service checks, parser and M03 / M04
# path run on that rendering. Template wording contains no digits: every number in a rendering is a submitted value.
FORMAT_FULL, FORMAT_COMPACT = "full", "compact"
PROMPT_VERSION_COMPACT = "r7-compact-2"     # -2: whole-number session targets, direction derived (2026-12-11)
EXERCISE_KINDS = ("sets", "reps", "load_kg", "rest_s")

_RESEARCH_ID = {"request_id": {"type": "string"}, "input_hash": {"type": "string"}, "week": {"type": "integer"},
                "evidence_cutoff": {"type": "string"}, "model_self_report": _NSTR}
RESEARCH_SCHEMA_COMPACT_ANALYTICS = {
    "type": "object", "additionalProperties": False,
    "required": ["request_id", "input_hash", "phase", "week", "evidence_cutoff"],
    "properties": dict(_RESEARCH_ID, phase={"const": "analytics"})}
RESEARCH_SCHEMA_COMPACT_GUIDANCE = {
    "type": "object", "additionalProperties": False,
    "required": ["request_id", "input_hash", "phase", "week", "evidence_cutoff"],
    "properties": dict(_RESEARCH_ID, phase={"const": "guidance"})}
_ARR_S = {"type": "array", "items": {"type": "string"}}
COMPACT_ANALYTICS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["status", "findings", "self_monitoring"],
    "properties": {
        "status": {"enum": ["answered", "cannot_answer"]},
        "findings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["metric", "value", "unit", "evidence"],
            "properties": {"metric": {"type": "string"}, "value": _NUMN, "unit": _NSTR, "evidence": _ARR_S}}},
        "self_monitoring": {"type": "object", "additionalProperties": False,
                            "required": ["sessions_per_week_4wk", "sleep_mean_h_7d"],
                            "properties": {"sessions_per_week_4wk": _NUMN, "sleep_mean_h_7d": _NUMN}}}}
COMPACT_TARGET_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["kind", "exercise", "value", "value_max", "reference", "evidence"],
    "properties": {
        "kind": {"enum": sorted(TARGET_KINDS)}, "exercise": _NSTR,
        "value": {"type": "number"}, "value_max": _NUMN,
        "reference": {"type": ["object", "null"], "additionalProperties": False, "required": ["value", "observed_at", "evidence"],
                      "properties": {"value": {"type": "number"}, "observed_at": {"type": "string"}, "evidence": {"type": "string"}}},
        "evidence": _ARR_S}}
COMPACT_GUIDANCE_SCHEMA = {
    "type": ["object", "null"], "additionalProperties": False, "required": ["targets"],
    "properties": {"targets": {"type": "array", "items": COMPACT_TARGET_SCHEMA}}}

RESEARCH_ADDENDUM_COMPACT = """Research run (FG-RESET-001-R7), compact answer format.
- The simulated user never reads text. You do NOT write natural-language answers. You submit short structured fields
  only (`answer_format`, `compact_schema`); Python renders the FitGraph answer / guidance with a fixed template and runs
  the service checks on that rendering. Ignore the parts of `instructions` that ask for prose (answer text,
  hypotheses, alternative explanations, limitations); the analysis itself (tools, ontology, evidence) is unchanged.
- Use only this request's evidence and tool outputs (via the command in `how_to_call_tools`) and what this same
  user's earlier weeks showed you in this conversation. Never use another user's data.
- Evidence a1 is the FitGraph Analytics page (computed by the service, not by you).
- Analytics: `status` answered | cannot_answer. `findings`: each a short label `metric` (no digits in the label), its
  `value` and `unit` exactly as in a tool output (or null), and the evidence ids. An answered analysis must cite at
  least one evidence id from explore_ontology (x..), sparql_query (q..), extend_kg (k..) or run_scenario (s..), not
  only a1. `self_monitoring`: the weekly sessions (mean of the last complete weeks) and the 7-day sleep mean copied
  from a1, or null to leave them out of the user's report.
- Guidance: `targets`, one per quantitative target for the coming week. Exercise kinds (sets, reps, load_kg, rest_s)
  need the exercise code and become the next-session prescription; every other kind becomes its own item. Whole
  numbers for sets, reps, rest_s, caffeine_latest_h and sessions_per_week (a week plan has whole training days; to
  keep a mean of 4.5 sessions, choose 4 or 5). reps, sessions_per_week and sleep_h may be a range (value ..
  value_max). `reference` = the observed value you started from, real-valued as observed (value, ISO time at or
  before the cutoff, the evidence id that shows it) or null. No direction field: Python derives it from the value
  and the reference. `targets: []` or `guidance: null` = no guidance this week.
- Every number must appear in a tool output (prescribed exercise numbers excepted, within the service limits). No
  causal wording in labels. Insufficient data is reported as such. You never decide acceptance, adherence or
  physiology."""

_KIND_ITEM = {  # kind -> (guidance type, title, template); {v} / {r} are the submitted value / range, no other digits
    "sessions_per_week": ("frequency", "운동 빈도", "주 {r}회 운동"),
    "sleep_h": ("rest_recovery", "수면", "수면 {r}시간"),
    "caffeine_mg_day": ("lifestyle", "카페인", "카페인 하루 {v}mg"),
    "caffeine_latest_h": ("lifestyle", "카페인 시간", "카페인은 {v}시 이전까지"),
    "protein_g_per_kg": ("lifestyle", "단백질", "단백질 {v} g/kg"),
    "energy_kcal_day": ("lifestyle", "섭취 열량", "섭취 열량 하루 {v}kcal"),
}
# Whole numbers: what the frozen model can execute in one week (a week plan has whole training days, sets, reps,
# seconds; the parser reads a session count as a whole number). Observed references stay real-valued (e.g. 4.5).
_INT_KINDS = {"sets", "reps", "rest_s", "caffeine_latest_h", "sessions_per_week"}


def derived_direction(t: dict) -> str:
    """The direction is not submitted: it follows from the target and the observed reference (redundant field)."""
    ref = t.get("reference")
    v = float(t["value"])
    if ref is not None:
        rv = float(ref["value"])
        return "increase" if v > rv else "decrease" if v < rv else "keep"
    if t["kind"] == "energy_pct":
        return "decrease" if v < 0 else "increase"
    return "increase"


def _fmt(x) -> str:
    return norm_num(x)


def render_analytics(compact: dict) -> tuple[dict, dict]:
    """compact analytics -> (service ANSWER_SCHEMA object, research.self_monitoring). Fixed template, no digits of its own."""
    sm_in = compact.get("self_monitoring") or {}
    s4, h = sm_in.get("sessions_per_week_4wk"), sm_in.get("sleep_mean_h_7d")
    parts = ["이번 주 분석 결과입니다." if compact["status"] == "answered" else "현재 기록으로는 이번 주 분석 결과를 드릴 수 없습니다."]
    if s4 is not None:
        parts.append(f"최근 완료된 주의 평균 운동 횟수는 주 {_fmt(s4)}회입니다.")
    if h is not None:
        parts.append(f"최근 일주일 평균 수면 시간은 {_fmt(h)}시간입니다.")
    kf = []
    for f in compact.get("findings") or []:
        st = f["metric"] if f.get("value") is None else f"{f['metric']}: {_fmt(f['value'])}{(' ' + f['unit']) if f.get('unit') else ''}"
        kf.append({"statement": st, "evidence": list(f.get("evidence") or [])})
    ans = {"status": compact["status"], "answer": " ".join(parts), "key_findings": kf, "factors": [],
           "agreements_and_conflicts": [], "alternative_explanations": [], "hypotheses": [], "limitations": [],
           "clarification": None, "guidance": None}
    sm = {"sessions_per_week_4wk": s4, "sleep_mean_h_7d": h,
          "evidence": [SNAPSHOT_ID] if (s4 is not None or h is not None) else []}
    return ans, sm


def compact_guidance_errors(compact: dict | None) -> list[str]:
    """Format rules of the compact guidance that the template needs (integers, ranges, codes); service / research checks follow."""
    err = []
    for j, t in enumerate((compact or {}).get("targets") or []):
        p, k = f"$.guidance.targets[{j}]", t.get("kind")
        need_ex = TARGET_KINDS[k][2]
        if need_ex and not t.get("exercise"):
            err.append(f"{p}: exercise code required for {k}")
        if not need_ex and t.get("exercise"):
            err.append(f"{p}: exercise not allowed for {k}")
        vals = [t["value"]] + ([t["value_max"]] if t.get("value_max") is not None else [])
        if k in _INT_KINDS and any(float(v) != int(v) for v in vals):
            err.append(f"{p}: {k} must be an integer")
        if t.get("value_max") is not None and k not in ("reps", "sessions_per_week", "sleep_h"):
            err.append(f"{p}: value_max (a range) is only for reps, sessions_per_week and sleep_h")
        if t.get("value_max") is not None and t["value_max"] < t["value"]:
            err.append(f"{p}: value_max below value")
        if k == "energy_pct" and t["value"] == 0:
            err.append(f"{p}: energy_pct 0 is no change (leave the target out)")
    return err


def render_guidance(compact: dict | None) -> tuple[dict | None, list[dict]]:
    """compact guidance -> (service GUIDANCE_SCHEMA object or None, research targets with item index / unit / validity).
    Exercise targets form one next-session item (one prescription per exercise); every other target is its own item."""
    targets = list((compact or {}).get("targets") or [])
    if not targets:
        return None, []
    items, full = [], []
    ex_t = [t for t in targets if t["kind"] in EXERCISE_KINDS]
    if ex_t:
        order, presc = [], {}
        for t in ex_t:
            e = t["exercise"]
            if e not in presc:
                order.append(e)
                presc[e] = {"exercise": e, "sets": None, "reps": None, "reps_max": None, "weight_kg": None,
                            "rest_seconds": None, "note": ""}
            p = presc[e]
            if t["kind"] == "sets":
                p["sets"] = int(t["value"])
            elif t["kind"] == "reps":
                p["reps"] = int(t["value"])
                p["reps_max"] = int(t["value_max"]) if t.get("value_max") is not None else None
            elif t["kind"] == "load_kg":
                p["weight_kg"] = float(t["value"])
            else:
                p["rest_seconds"] = int(t["value"])
        lines = []
        for e in order:
            p, bits = presc[e], []
            if p["sets"] is not None:
                bits.append(f"{p['sets']}세트")
            if p["reps"] is not None:
                bits.append(f"{p['reps']}~{p['reps_max']}회" if p["reps_max"] is not None else f"{p['reps']}회")
            if p["weight_kg"] is not None:
                bits.append(f"{_fmt(p['weight_kg'])}kg")
            if p["rest_seconds"] is not None:
                bits.append(f"휴식 {p['rest_seconds']}초")
            lines.append(f"{e}: {', '.join(bits)}")
        items.append({"type": "next_session", "title": "다음 세션 처방", "recommendation": "; ".join(lines),
                      "reasons": [], "evidence": sorted({i for t in ex_t for i in t.get("evidence") or []}),
                      "conditions": [], "uncertainty": [], "exercises": [presc[e] for e in order]})
        full += [dict(t, guidance_item=0) for t in ex_t]
    for t in targets:
        if t["kind"] in EXERCISE_KINDS:
            continue
        v = t["value"]
        if t["kind"] == "energy_pct":
            gtype, title, rec = "lifestyle", "섭취 열량", f"섭취 열량을 {_fmt(abs(v))}% {'줄이기' if v < 0 else '늘리기'}"
        else:
            gtype, title, tpl = _KIND_ITEM[t["kind"]]
            r = _fmt(v) if t.get("value_max") is None else f"{_fmt(v)}~{_fmt(t['value_max'])}"
            rec = tpl.format(v=_fmt(v), r=r)
        items.append({"type": gtype, "title": title, "recommendation": rec, "reasons": [],
                      "evidence": list(t.get("evidence") or []), "conditions": [], "uncertainty": [], "exercises": []})
        full.append(dict(t, guidance_item=len(items) - 1))
    full = [dict(t, direction=derived_direction(t), unit=TARGET_KINDS[t["kind"]][0], valid_days=7, constraints=[]) for t in full]
    return {"summary": "이번 주 가이드", "items": items}, full


_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def norm_num(x) -> str:
    """Same normalisation as the service checker (app.scenarios.answer._norm)."""
    f = float(x)
    return str(int(f)) if f == int(f) else str(round(f, 3))


def numbers_in(obj) -> set[str]:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    return {norm_num(m) for m in _NUM.findall(s)}


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def before_cutoff(observed_at, cutoff_iso: str) -> bool:
    """observed_at (ISO date or date-time; naive = the cutoff's zone) is at or before the cutoff."""
    from datetime import datetime
    try:
        c = datetime.fromisoformat(cutoff_iso)
        o = datetime.fromisoformat(str(observed_at))
    except (TypeError, ValueError):
        return False
    if o.tzinfo is None:
        o = o.replace(tzinfo=c.tzinfo)
    return o <= c


def request_id(run_id: str, lane: str, person: int, week: int, phase: str) -> str:
    return "rq-" + sha([run_id, lane, person, week, phase])[:12]


# ------------------------------------------------------------------ minimal JSON-schema check (no dependency)
def schema_errors(obj, schema: dict, path: str = "$") -> list[str]:
    err = []
    t = schema.get("type")
    if "const" in schema and obj != schema["const"]:
        return [f"{path}: must be {schema['const']!r}"]
    if "enum" in schema and obj not in schema["enum"]:
        return [f"{path}: {obj!r} not in {schema['enum']}"]
    if t is not None:
        types = t if isinstance(t, list) else [t]
        ok = any((tt == "null" and obj is None) or (tt == "string" and isinstance(obj, str))
                 or (tt == "integer" and isinstance(obj, int) and not isinstance(obj, bool))
                 or (tt == "number" and isinstance(obj, (int, float)) and not isinstance(obj, bool)
                     and math.isfinite(float(obj)))
                 or (tt == "boolean" and isinstance(obj, bool)) or (tt == "array" and isinstance(obj, list))
                 or (tt == "object" and isinstance(obj, dict)) for tt in types)
        if not ok:
            return [f"{path}: type {type(obj).__name__} is not {t}"]
    if isinstance(obj, dict):
        for k in schema.get("required", []):
            if k not in obj:
                err.append(f"{path}: missing '{k}'")
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            err += [f"{path}: unexpected '{k}'" for k in obj if k not in props]
        for k, sub in props.items():
            if k in obj:
                err += schema_errors(obj[k], sub, f"{path}.{k}")
    if isinstance(obj, list) and "items" in schema:
        for i, v in enumerate(obj):
            err += schema_errors(v, schema["items"], f"{path}[{i}]")
    return err


# ------------------------------------------------------------------ envelope (identity, freshness, single use)
def envelope_errors(research: dict | None, req: dict, consumed: set[str]) -> list[str]:
    if not isinstance(research, dict):
        return ["missing 'research' block"]
    err = []
    if research.get("request_id") != req["request_id"]:
        err.append(f"request_id {research.get('request_id')!r} is not the open request {req['request_id']}")
    if research.get("input_hash") != req["input_hash"]:
        err.append("input_hash does not match the open request (stale or foreign answer)")
    if research.get("phase") != req["phase"]:
        err.append(f"phase {research.get('phase')!r} is not {req['phase']}")
    if research.get("week") != req["week"]:
        err.append(f"week {research.get('week')!r} is not {req['week']}")
    if research.get("evidence_cutoff") != req["evidence_cutoff"]:
        err.append("evidence_cutoff does not match the request")
    if req["request_id"] in consumed:
        err.append("this request was already answered and consumed (duplicate)")
    return err


# ------------------------------------------------------------------ analytics: research rules and the M03 signals
def analytics_research_errors(ans: dict, research: dict, snapshot: dict, evidence_ids: set[str],
                              evidence_tools: dict[str, str]) -> list[str]:
    """snapshot: the service-computed values of a1 (sessions_per_week_4wk, sleep_mean_h_7d; None when not computable)."""
    err = []
    cited = {i for f in (ans.get("key_findings") or []) + (ans.get("factors") or []) for i in f.get("evidence") or []}
    if ans.get("status") == "answered" and not any(evidence_tools.get(i, "")[:1] in REASONING_PREFIXES or
                                                   i[:1] in REASONING_PREFIXES for i in cited if i != SNAPSHOT_ID):
        err.append("an answered analysis must cite at least one ontology / SPARQL / KG / scenario evidence id "
                   "(x.., q.., k.., s..), not only a1")
    sm = research.get("self_monitoring") or {}
    text = " ".join([ans.get("answer") or ""] + [f.get("statement") or "" for f in ans.get("key_findings") or []])
    shown = numbers_in(text)
    for k in ("sessions_per_week_4wk", "sleep_mean_h_7d"):
        v = sm.get(k)
        if v is None:
            continue
        ref = snapshot.get(k)
        if ref is None:
            err.append(f"self_monitoring.{k}={v} but a1 has no such value")
        elif abs(float(v) - float(ref)) > TOL_SIGNAL:
            err.append(f"self_monitoring.{k}={v} differs from a1 ({ref})")
        elif norm_num(v) not in shown and norm_num(round(float(v), 1)) not in shown:
            err.append(f"self_monitoring.{k}={v} is not stated in the answer text (natural language and structure differ)")
    if any(sm.get(k) is not None for k in ("sessions_per_week_4wk", "sleep_mean_h_7d")):
        if SNAPSHOT_ID not in (sm.get("evidence") or []):
            err.append("self_monitoring values must cite a1")
    unknown = sorted(set(sm.get("evidence") or []) - evidence_ids)
    if unknown:
        err.append(f"self_monitoring cites unknown evidence {unknown}")
    return err


def insight_for_m03(accepted: bool, ans_status: str | None, research: dict | None, private: dict) -> dict:
    """The frozen M03 input I (behaviour_v2 contract F1: status, sessions_4wk_mean, sleep_mean_h).

    Values are the service-computed ones (never LLM arithmetic); a value acts only if the accepted answer showed it.
    status: valid (answer accepted, 'answered', and the service evidence has a complete week with records),
    insufficient (answer says it cannot answer / clarify, or no complete week), missing (no evidence), error (failed)."""
    base = dict(source="fitgraph_r7_chat_reasoner", sessions_4wk_mean=None, sleep_mean_h=None)
    if not accepted:
        return dict(base, status="error")
    st = private.get("status")
    if st != "valid":
        return dict(base, status=st or "missing")
    if ans_status != "answered":
        return dict(base, status="insufficient")
    sm = (research or {}).get("self_monitoring") or {}
    return dict(base, status="valid",
                sessions_4wk_mean=private.get("sessions_4wk_mean") if sm.get("sessions_per_week_4wk") is not None else None,
                sleep_mean_h=private.get("sleep_mean_h") if sm.get("sleep_mean_h_7d") is not None else None)


# ------------------------------------------------------------------ guidance: structured targets vs parser
def parsed_key(item: dict, sim_to_fg: dict) -> tuple[str, str | None, float] | None:
    """The canonical (kind, fitgraph exercise, value) of one parser item (guidance_parser contract)."""
    tv = item["target_var"]
    c = item.get("constraints") or {}
    if ":" in tv:
        kind, ex = tv.split(":", 1)
        fg = sim_to_fg.get(ex, ex)
        k = {"sets_ex": "sets", "add_ex": "sets", "load_abs_ex": "load_kg", "reps_ex": "reps", "rest_ex": "rest_s"}.get(kind)
        return (k, fg, float(item["value"])) if k else None
    if tv == "sessions_per_week":
        return ("sessions_per_week", None, float(item["value"]))
    if tv == "bedtime":
        return ("sleep_h", None, float(c["target_sleep_h"])) if "target_sleep_h" in c else None
    if tv == "caffeine_rel":
        return ("caffeine_mg_day", None, float(c["target_mg_day"])) if "target_mg_day" in c else None
    if tv == "caffeine_latest_h":
        return ("caffeine_latest_h", None, float(item["value"]))
    if tv == "protein_g_per_kg":
        return ("protein_g_per_kg", None, float(item["value"]))
    if tv == "energy_rel":
        if "target_kcal_day" in c:
            return ("energy_kcal_day", None, float(c["target_kcal_day"]))
        return ("energy_pct", None, round(float(item["value"]) * 100.0, 6))
    return None


def _match(t: dict, val: float) -> bool:
    tol = TARGET_KINDS[t["kind"]][1]
    lo, hi = float(t["value"]), float(t["value_max"]) if t.get("value_max") is not None else float(t["value"])
    if t["kind"] == "reps" and t.get("value_max") is not None:
        return abs(val - (lo + hi) / 2.0) <= tol
    return lo - tol <= val <= hi + tol


def guidance_target_errors(guidance: dict | None, targets: list[dict], parsed: list[dict], parse_log: list[dict],
                           stored_items: list[dict], evidence_ids: set[str], evidence_out: dict[str, str],
                           cutoff_iso: str, sim_to_fg: dict) -> tuple[list[str], list[dict], list[dict]]:
    """-> (errors, agreed parser items, diagnostics). Natural language / prescription -> parser (existing contract) and the
    session's structured targets must say the same; otherwise the answer goes back once (then the week's guidance fails)."""
    err, diag = [], []
    g_items = (guidance or {}).get("items") or []
    if not g_items:
        if targets:
            err.append("targets given but the guidance has no item")
        return err, [], diag
    seen = set()
    for j, t in enumerate(targets):
        p = f"targets[{j}]"
        k = t.get("kind")
        if k not in TARGET_KINDS:
            err.append(f"{p}: unsupported kind {k!r}")
            continue
        unit, _, need_ex = TARGET_KINDS[k]
        if t.get("unit") != unit:
            err.append(f"{p}: unit {t.get('unit')!r} is not {unit!r} for {k}")
        if need_ex != bool(t.get("exercise")):
            err.append(f"{p}: exercise {'required' if need_ex else 'not allowed'} for {k}")
        if t.get("valid_days") != 7:
            err.append(f"{p}: valid_days must be 7 (weekly guidance contract)")
        gi = t.get("guidance_item")
        if not isinstance(gi, int) or not 0 <= gi < len(g_items):
            err.append(f"{p}: guidance_item {gi!r} does not exist")
            continue
        key = (k, t.get("exercise"))
        if key in seen:
            err.append(f"{p}: duplicate target {key}")
        seen.add(key)
        unknown = sorted(set(t.get("evidence") or []) - evidence_ids)
        if unknown or not t.get("evidence"):
            err.append(f"{p}: evidence {t.get('evidence')} missing or unknown {unknown}")
        ref = t.get("reference")
        if ref is not None:
            rid = ref.get("evidence")
            if rid not in evidence_ids:
                err.append(f"{p}: reference evidence {rid!r} unknown")
            elif norm_num(ref.get("value")) not in numbers_in(evidence_out.get(rid, "")):
                err.append(f"{p}: reference value {ref.get('value')} does not appear in evidence {rid}")
            if not before_cutoff(ref.get("observed_at"), cutoff_iso):
                err.append(f"{p}: reference observed_at {ref.get('observed_at')!r} is not an ISO time at or before the evidence cutoff")
            d = t.get("direction")
            v, rv = float(t["value"]), float(ref["value"])
            if d == "increase" and not v > rv or d == "decrease" and not v < rv or d == "keep" and abs(v - rv) > 1e-9:
                err.append(f"{p}: direction {d} contradicts value {v} vs reference {rv}")
        gitem = g_items[gi]
        if need_ex:
            presc = [e for e in gitem.get("exercises") or [] if e.get("exercise") == t.get("exercise")]
            if not presc:
                err.append(f"{p}: exercise {t.get('exercise')} is not prescribed in guidance item {gi}")
            else:
                fld = EXERCISE_FIELDS[k]
                pv = presc[0].get(fld)
                if k == "reps":
                    rmax = presc[0].get("reps_max")
                    ok = pv is not None and abs(float(t["value"]) - pv) <= 1e-9 and (
                        (t.get("value_max") is None and rmax in (None, pv)) or
                        (t.get("value_max") is not None and rmax is not None and abs(float(t["value_max"]) - rmax) <= 1e-9))
                else:
                    ok = pv is not None and abs(float(t["value"]) - float(pv)) <= TARGET_KINDS[k][1] + 1e-9
                if not ok:
                    err.append(f"{p}: {k}={t['value']} differs from the prescription of item {gi} ({fld}={pv})")
        else:
            txt = " ".join([gitem.get("title") or "", gitem.get("recommendation") or ""])
            nums = numbers_in(txt)
            # energy_pct is signed (-10 = 10 % less); the text states the magnitude with a direction word ("10% 줄이기"),
            # which is what the parser reads, so the magnitude is compared
            shown = norm_num(abs(float(t["value"]))) if k == "energy_pct" else norm_num(t["value"])
            if shown not in nums:
                err.append(f"{p}: value {t['value']} is not stated in the text of guidance item {gi}")
    # every parser item must have its structured target
    src_of = {s.get("item_id"): n for n, s in enumerate(stored_items)}
    agreed = []
    for it in parsed:
        pk = parsed_key(it, sim_to_fg)
        gi = src_of.get(it.get("source_item_id"))
        if pk is None:
            err.append(f"parser item {it['target_var']} has no structured counterpart kind")
            continue
        k, ex, val = pk
        cands = [t for t in targets if t.get("kind") == k and (t.get("exercise") or None) == ex
                 and (gi is None or t.get("guidance_item") == gi)]
        if not cands:
            err.append(f"the parser reads {k}{' ' + ex if ex else ''} = {val:g} from item {gi} but no structured target says so")
        elif not _match(cands[0], val):
            err.append(f"the parser reads {k}{' ' + ex if ex else ''} = {val:g} from item {gi}; the structured target says "
                       f"{cands[0]['value']}{'-' + str(cands[0]['value_max']) if cands[0].get('value_max') is not None else ''}")
        else:
            agreed.append(it)
    # every text-kind target must be read by the parser (or be a recorded 'keep')
    log_by_src = {r.get("source_item_id"): r for r in parse_log}
    pk_all = {(parsed_key(it, sim_to_fg) or (None,))[0:2] + (src_of.get(it.get("source_item_id")),) for it in parsed}
    for j, t in enumerate(targets):
        k = t.get("kind")
        if k not in TARGET_KINDS or TARGET_KINDS[k][2]:
            continue
        gi = t.get("guidance_item")
        if (k, None, gi) in pk_all:
            continue
        srow = log_by_src.get(stored_items[gi]["item_id"]) if isinstance(gi, int) and 0 <= gi < len(stored_items) else None
        if srow and any(str(f).startswith("keep") for f in srow.get("fields") or []):
            diag.append(dict(target=j, note="parser: keep (equals the current plan or already met)"))
            continue
        err.append(f"targets[{j}]: {k}={t.get('value')} is not read from the natural language of item {gi} by the "
                   f"parser (reason: {(srow or {}).get('reason')}); say it in the item text as a number with its unit")
    return err, agreed, diag
