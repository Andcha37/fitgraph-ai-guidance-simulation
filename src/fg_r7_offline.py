"""FG-RESET-001-R7 PRELAUNCH offline validation (no LLM): mock and replay reasoners drive the real R7 request / tool /
submit path, the real lane DBs, the real FitGraph agent tools (ontology, SPARQL, KG extension, S01-S08) and checks.

Mock and replay answers are test fixtures. They are never reported as Sonnet / LLM results.

  .\\r7.ps1 offline <run> [--persons 2] [--weeks 52]      full validation -> calibration/fg_r7_offline_validation.json
  .\\r7.ps1 scenario-map                                    -> calibration/fg_r7_scenario_map.json
  .\\r7.ps1 audit <run> <lane>                              DB read-back, SHACL and adherence reconcile of a lane
Lanes of the validation run: L1 = A (mock), L2 = B (mock, with injected invalid / failing answers), L3 = B0 (world B
without Guidance, analytics answers replayed from A): null check B0 = A and the A lane is interrupted and resumed in a
new process half-way.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fg_r7 as R7  # noqa: E402
import fg_r7_contract as C  # noqa: E402

CAL = os.path.join(R7.ROOT, "calibration")
SESSIONS_Q = "SELECT (COUNT(DISTINCT ?s) AS ?sessions) WHERE { ?s a fg:ExerciseSession }"


# ------------------------------------------------------------------ mock reasoner (deterministic test fixture)
def mock_analytics(req: dict, tool) -> dict:
    a1 = req["evidence"][0]
    x = tool("explore_ontology", {"module": None, "term": "ExerciseSession"})
    q = tool("sparql_query", {"query": SESSIONS_Q, "purpose": "recorded sessions"})
    top = tool("sparql_query", {"query": _top_sets(), "purpose": "most recorded exercises and their top working load"})
    kq = _extend_meal_session(tool)
    codes = [r.get("code") for r in (top.get("rows") or []) if r.get("code") in _readable()]
    sid = f"S0{(req['week'] - 1) % 8 + 1}"
    ex = codes[0] if codes and sid in ("S03", "S04", "S05", "S06") else None
    s = tool("run_scenario", {"scenario_id": sid, "exercise": ex, "muscle": None, "weeks": 8, "purpose": "weekly review"})
    s4, h = a1.get("sessions_per_week_4wk"), a1.get("sleep_mean_h_7d")
    parts = []
    if s4 is not None:
        parts.append(f"FitGraph 기록 기준 최근 완료된 주의 평균 운동 횟수는 주 {C.norm_num(s4)}회입니다.")
    if h is not None:
        parts.append(f"최근 일주일 평균 수면 시간은 {C.norm_num(h)}시간입니다.")
    parts.append(f"{sid} 분석 결과는 근거 {s['evidence_id']}에 있습니다. 관측 기록만으로 인과 관계를 단정할 수는 없습니다.")
    kf = [{"statement": f"{sid} 분석을 실행했습니다", "evidence": [s["evidence_id"]]}]
    if s4 is not None:
        kf.insert(0, {"statement": f"최근 평균 운동 횟수 주 {C.norm_num(s4)}회", "evidence": ["a1"]})
    ans = {"status": "answered", "answer": " ".join(parts), "key_findings": kf,
           "factors": [{"name": "운동 세션", "concepts": ["ExerciseSession"], "relation": "기록된 운동 세션",
                        "evidence": [x["evidence_id"], q["evidence_id"]], "status": "analysed"}]
                      + ([{"name": "운동 전 식사", "concepts": ["Meal", "ExerciseSession"], "relation": "세션 전에 기록된 식사",
                           "evidence": kq, "status": "analysed"}] if kq else []),
           "agreements_and_conflicts": [], "alternative_explanations": [], "hypotheses": [],
           "limitations": ["관측 기록만으로 인과를 판단할 수 없습니다."], "clarification": None, "guidance": None}
    if _compact(req):
        f = ([{"metric": "최근 완료된 주의 평균 운동 횟수", "value": s4, "unit": "회/주", "evidence": ["a1"]}] if s4 is not None else [])
        f += [{"metric": f"{sid} 분석 실행", "value": None, "unit": None, "evidence": [s["evidence_id"]]},
              {"metric": "기록된 운동 세션", "value": None, "unit": None, "evidence": [x["evidence_id"], q["evidence_id"]]}]
        f += [{"metric": "운동 전 식사와 세션의 연결", "value": None, "unit": None, "evidence": kq}] if kq else []
        return {"answer": {"status": "answered", "findings": f,
                           "self_monitoring": {"sessions_per_week_4wk": s4, "sleep_mean_h_7d": h}}, "research": _env(req)}
    return {"answer": ans, "research": _env(req, self_monitoring={"sessions_per_week_4wk": s4, "sleep_mean_h_7d": h,
                                                                  "evidence": ["a1"]})}


def _compact(req) -> bool:
    """The request's protocol says which answer format the run uses (the mock answers like a reasoner would)."""
    return R7._j(req["protocol_file"]).get("answer_format_name") == C.FORMAT_COMPACT


MEAL_BEFORE_SESSION = ("SELECT ?meal ?sess WHERE { { SELECT ?sess ?st WHERE { ?sess a fg:ExerciseSession ; fg:startedAt ?st } "
                       "ORDER BY DESC(?st) LIMIT 1 } ?meal a fg:Meal ; fg:occurredAt ?mt . FILTER(?mt < ?st) } "
                       "ORDER BY DESC(?mt) LIMIT 1")


def _extend_meal_session(tool):
    """KG extension as in the service tests: relate the latest session to the last meal eaten before it
    (basis data, supported by an ASK on the records), then query the run graph through the derived triple."""
    pair = (tool("sparql_query", {"query": MEAL_BEFORE_SESSION, "purpose": "latest meal before a session"}).get("rows") or [None])[0]
    if not pair:
        return []
    full = lambda v: v.replace("data:", "https://w3id.org/fitgraph/data/")  # noqa: E731
    k = tool("extend_kg", {"triples": [{"subject": pair["meal"], "predicate": "fg:associatedWithSession", "object": pair["sess"],
                                        "object_is_iri": True, "datatype": None}], "basis": "data",
                           "support_query": f"ASK {{ <{full(pair['meal'])}> fg:occurredAt ?m . <{full(pair['sess'])}> fg:startedAt ?s . "
                                            f"FILTER(?s > ?m) }}", "rationale": "the meal was eaten before the session started"})
    if k.get("status") != "added":
        return []
    u = tool("sparql_query", {"query": "SELECT (COUNT(*) AS ?n) WHERE { ?m a fg:Meal ; fg:associatedWithSession ?s }",
                              "purpose": "meals related to a session in this run's graph"})
    return [k["evidence_id"], u["evidence_id"]]


def _top_sets():
    sys.path.insert(0, R7.BACKEND)
    from app.agent.mock_planner import TOP_SETS
    return TOP_SETS


def _readable():
    """FitGraph exercise codes the frozen guidance parser maps to a simulated exercise."""
    import guidance_parser as gp
    return {v for v in gp.SIM_TO_FG.values() if v}


TIMING_KEYS = {"ms", "elapsed_ms", "duration_ms", "seconds"}


def _no_timing(x):
    """Tool output without wall-clock timing fields (the only part allowed to differ between two executions)."""
    if isinstance(x, dict):
        return {k: _no_timing(v) for k, v in x.items() if k not in TIMING_KEYS}
    if isinstance(x, list):
        return [_no_timing(v) for v in x]
    return x


def _env(req, **kw):
    return dict(request_id=req["request_id"], input_hash=req["input_hash"], phase=req["phase"], week=req["week"],
                evidence_cutoff=req["evidence_cutoff"], model_self_report="offline mock reasoner (not an LLM)", **kw)


def mock_guidance(req: dict, tool) -> dict:
    a1 = req["evidence"][0]
    q = tool("sparql_query", {"query": _top_sets(), "purpose": "heaviest recorded working loads"})
    rows = [r for r in (q.get("rows") or []) if r.get("code") in _readable() and r.get("top_kg") is not None]
    items, targets = [], []
    if rows:
        exs = [{"exercise": r["code"], "sets": 3, "reps": 5, "reps_max": 8, "weight_kg": float(r["top_kg"]), "rest_seconds": 180,
                "note": ""} for r in rows]
        items.append({"type": "next_session", "title": "다음 세션 계획",
                      "recommendation": "다음 세션에서 기록된 최고 작업 중량으로 3세트 5-8회를 수행하고 세트 사이에 180초 쉬세요.",
                      "reasons": ["최근 기록된 최고 작업 중량을 기준으로 했습니다."], "evidence": [q["evidence_id"]],
                      "conditions": [], "uncertainty": ["기록만으로 다음 세션 수행을 예측할 수 없습니다."], "exercises": exs})
        for e in exs:
            ref = {"value": e["weight_kg"], "observed_at": req["today"], "evidence": q["evidence_id"]}
            targets += [dict(guidance_item=0, kind="load_kg", exercise=e["exercise"], direction="keep", value=e["weight_kg"],
                             value_max=None, unit="kg", reference=ref, valid_days=7, constraints=[], evidence=[q["evidence_id"]]),
                        dict(guidance_item=0, kind="sets", exercise=e["exercise"], direction="keep", value=3, value_max=None,
                             unit="sets/session", reference=None, valid_days=7, constraints=[], evidence=[q["evidence_id"]]),
                        dict(guidance_item=0, kind="reps", exercise=e["exercise"], direction="keep", value=5, value_max=8,
                             unit="reps", reference=None, valid_days=7, constraints=[], evidence=[q["evidence_id"]]),
                        dict(guidance_item=0, kind="rest_s", exercise=e["exercise"], direction="keep", value=180, value_max=None,
                             unit="s", reference=None, valid_days=7, constraints=[], evidence=[q["evidence_id"]])]
    weeks = [w["sessions"] for w in a1.get("weeks") or [] if not w.get("partial") and w.get("sessions")]
    s4 = a1.get("sessions_per_week_4wk")
    if weeks and s4 is not None:
        n = int(max(weeks))
        items.append({"type": "frequency", "title": "운동 빈도", "recommendation": f"주 {n}회 운동을 목표로 하세요.",
                      "reasons": ["최근 완료된 주의 기록을 기준으로 했습니다."], "evidence": ["a1"], "conditions": [],
                      "uncertainty": [], "exercises": []})
        targets.append(dict(guidance_item=len(items) - 1, kind="sessions_per_week", exercise=None,
                            direction="increase" if n > s4 else ("decrease" if n < s4 else "keep"), value=n, value_max=None,
                            unit="sessions/week", reference={"value": s4, "observed_at": req["today"], "evidence": "a1"},
                            valid_days=7, constraints=[], evidence=["a1"]))
    g = {"summary": "기록 기반 주간 가이드", "items": items} if items else None
    if _compact(req):
        keep = ("kind", "exercise", "value", "value_max", "reference", "evidence")
        return {"guidance": {"targets": [{k: t[k] for k in keep} for t in targets]} if g else None, "research": _env(req)}
    return {"guidance": g, "research": _env(req, targets=targets if g else [])}


# ------------------------------------------------------------------ replay reasoner (recorded answers of another lane)
def replay_answer(src_run: str, src_lane: str, req: dict, tool, person: int) -> dict:
    run = R7.Run(src_run)
    led = run.ledger(src_lane)
    e = led.get((person, req["week"], req["phase"]))
    if e is None or not e["accepted"]:
        raise RuntimeError(f"no accepted source answer for person {person} week {req['week']} {req['phase']}")
    rdir = os.path.join(run.lane_dir(src_lane), "requests", e["request_id"])
    src_ev = R7._lines(os.path.join(rdir, "evidence.jsonl"))
    known = {x["evidence_id"] for x in req["evidence"] if isinstance(x, dict) and "evidence_id" in x}
    same = True
    for x in src_ev:
        if x["evidence_id"] in known or x["tool"] == C.SNAPSHOT_TOOL:
            continue
        out = tool(x["tool"], x["arguments"])
        same &= C.sha(_no_timing(out)) == C.sha(_no_timing(x["output"]))
    subs = sorted(os.listdir(os.path.join(rdir, "submissions")))
    ans = R7._j(os.path.join(rdir, "submissions", subs[-1]))
    ans = json.loads(json.dumps(ans))
    ans["research"].update(request_id=req["request_id"], input_hash=req["input_hash"], evidence_cutoff=req["evidence_cutoff"],
                           model_self_report=f"replay of {src_run}/{src_lane}/{e['request_id']} (not an LLM)")
    ans["_replay_tool_outputs_identical"] = same
    return ans


# ------------------------------------------------------------------ driver
def drive_lane(run_id: str, lane: str, mode: str, max_steps: int | None = None, src: tuple | None = None,
               inject: bool = False) -> dict:
    run = R7.Run(run_id)
    log = dict(lane=lane, mode=mode, steps=0, responses=[], injected=[], replay_identical=True)
    while True:
        if max_steps is not None and log["steps"] >= max_steps:
            log["stopped_after"] = log["steps"]
            break
        out = R7.cmd_next(run_id, lane, quiet=True)
        if out["status"] == "DONE":
            log["done"] = out
            break
        log["steps"] += 1
        st = R7._load_state(run, lane)
        o = st["open"]
        req = R7._j(R7._req_path(run, lane, o["request_id"]))

        def tool(name, args):
            import io
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                return R7.cmd_tool(run_id, lane, name, json.dumps(args, ensure_ascii=False))

        if mode == "replay":
            resp = replay_answer(src[0], src[1], req, tool, o["person"])
            log["replay_identical"] &= bool(resp.pop("_replay_tool_outputs_identical"))
        elif req["phase"] == "analytics":
            resp = mock_analytics(req, tool)
        else:
            resp = mock_guidance(req, tool)
        if inject:
            _inject(run_id, lane, req, resp, o, log)
        res = _quiet_submit(run_id, lane, resp)
        log["responses"].append(dict(week=req["week"], phase=req["phase"], status=res["status"]))
        if inject and o["person"] == R7._load_state(run, lane)["persons"][0] and req["week"] == 3 and res["status"] == "ACCEPTED":
            again = _quiet_submit(run_id, lane, resp)                    # the same answer once more after it was consumed
            log["injected"].append(dict(case="resubmit_after_consumption", status=again["status"], errors=again.get("errors")))
    return log


def _quiet_submit(run_id, lane, resp):
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return R7.cmd_submit(run_id, lane, None, response=resp)


def _inject(run_id, lane, req, resp, o, log):
    """Invalid answers on chosen requests of the first person (lane B only): each must be refused and logged."""
    first = R7._load_state(R7.Run(run_id), lane)["persons"][0]
    if o["person"] != first:
        return
    wk, ph = req["week"], req["phase"]
    bad = json.loads(json.dumps(resp))
    if wk == 2 and ph == "guidance":                          # the invalid-answer limit closes the request as failed
        lim = []
        for _ in range(C.MAX_INVALID):
            x = json.loads(json.dumps(resp))
            x["research"]["week"] = wk + 1
            lim.append(_quiet_submit(run_id, lane, x)["status"])
        log["injected"].append(dict(case="invalid_limit_closes_request", status=lim))
        resp.clear()
        resp.update(x)
    if wk == 2 and ph == "analytics":
        bad["research"]["request_id"] = "rq-000000000000"
        r = _quiet_submit(run_id, lane, bad)
        log["injected"].append(dict(case="foreign_request_id", status=r["status"], errors=r.get("errors")))
        bad = json.loads(json.dumps(resp))
        del bad["answer"]["findings" if _compact(req) else "factors"]
        r = _quiet_submit(run_id, lane, bad)
        log["injected"].append(dict(case="schema_error", status=r["status"], errors=r.get("errors")))
    if wk == 3 and ph == "analytics":
        stale = json.loads(json.dumps(resp))
        stale["research"]["input_hash"] = "0" * 64
        r = _quiet_submit(run_id, lane, stale)
        log["injected"].append(dict(case="stale_input_hash", status=r["status"], errors=r.get("errors")))
        _add_claim(req, bad, "다음 달 예상 중량", 4321, "kg", " 다음 달에는 4321kg을 들 수 있습니다.")
        r = _quiet_submit(run_id, lane, bad)
        log["injected"].append(dict(case="number_not_in_data_then_revised", status=r["status"], errors=r.get("errors")))
    sm = (resp["answer"] if _compact(req) else resp["research"]).get("self_monitoring") if ph == "analytics" else None
    if wk == 4 and ph == "analytics" and sm.get("sessions_per_week_4wk") is not None:
        bsm = (bad["answer"] if _compact(req) else bad["research"])["self_monitoring"]
        bsm["sessions_per_week_4wk"] = float(bsm["sessions_per_week_4wk"]) + 1
        r = _quiet_submit(run_id, lane, bad)
        log["injected"].append(dict(case="structured_differs_from_text_and_a1", status=r["status"], errors=r.get("errors")))
    tg = ((resp.get("guidance") or {}).get("targets") if _compact(req) else resp["research"].get("targets")) if ph == "guidance" else None
    if wk == 5 and ph == "guidance" and tg:
        btg = bad["guidance"]["targets"] if _compact(req) else bad["research"]["targets"]
        t = next((t for t in btg if t["kind"] == "load_kg"), None)
        if t and _compact(req):           # compact: the prescription is rendered from the targets, so the case is the load limit
            t["value"] = round(t["value"] * 1.5, 1)
            r = _quiet_submit(run_id, lane, bad)
            log["injected"].append(dict(case="load_above_service_limit", status=r["status"], errors=r.get("errors")))
        elif t:
            t["value"] = t["value"] + 2.5
            r = _quiet_submit(run_id, lane, bad)
            log["injected"].append(dict(case="target_differs_from_prescription", status=r["status"], errors=r.get("errors")))
    if wk == 6 and ph == "analytics":                         # fail twice: the week's Analytics is recorded as failed
        _add_claim(req, bad, "근력 변화", 9876, "%", " 근력이 9876% 늘었습니다.")
        r1 = _quiet_submit(run_id, lane, bad)
        r2 = _quiet_submit(run_id, lane, bad)
        log["injected"].append(dict(case="failed_after_revision", status=[r1["status"], r2["status"]], errors=r2.get("errors")))
        resp.clear()
        resp.update(bad)          # the driver's own submit below then meets a closed request and is refused


def _add_claim(req, bad, metric, value, unit, sentence):
    """A number that is in no tool output, stated in the answer (compact: as a finding; full: in the text)."""
    if _compact(req):
        ev = bad["answer"]["findings"][0]["evidence"] if bad["answer"]["findings"] else ["a1"]
        bad["answer"]["findings"].append({"metric": metric, "value": value, "unit": unit, "evidence": ev})
    else:
        bad["answer"]["answer"] += sentence


def _start_lane(run_id, lane, mode, extra=()):
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "lane", run_id, lane, mode, *extra], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def _finish_lane(proc, lane):
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"lane {lane} failed: {out[-3000:]} {err[-3000:]}")
    return json.loads(out.strip().splitlines()[-1])


def _subprocess_lane(run_id, lane, mode, extra=()):
    py = sys.executable
    r = subprocess.run([py, os.path.abspath(__file__), "lane", run_id, lane, mode, *extra], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0:
        raise RuntimeError(f"lane {lane} failed: {r.stdout[-3000:]} {r.stderr[-3000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main(pos, kw):
    run_id = pos[0]
    persons, weeks = int(kw.get("persons", 2)), int(kw.get("weeks", 52))
    fmt = kw.get("answer_format", C.FORMAT_COMPACT)
    if kw.get("layout") == "person":
        return main_person_layout(run_id, persons, weeks, fmt, kw)
    t0 = time.time()
    R7.cmd_init(run_id, persons=persons, weeks=weeks, reasoner="mock", lanes={"L1": "A", "L2": "B", "L3": "B0"},
                answer_format=fmt)
    logs = {}
    half = (weeks - 1) * persons // 2
    l2 = _start_lane(run_id, "L2", "mock", ("--inject", "1"))           # B runs in parallel (its own DB, lock, folder)
    logs["L1_part1"] = _subprocess_lane(run_id, "L1", "mock", ("--max-steps", str(half)))
    logs["L1_part2"] = _subprocess_lane(run_id, "L1", "mock")          # new process: resume from the ledger
    logs["L3"] = _subprocess_lane(run_id, "L3", "replay", ("--src", run_id, "L1"))
    logs["L2"] = _finish_lane(l2, "L2")
    aud = {lane: _subprocess_audit(run_id, lane) for lane in ("L1", "L2", "L3")}
    rep = report(run_id, logs, aud)
    rep["seconds"] = round(time.time() - t0, 1)
    out = kw.get("out") or os.path.join(CAL, "fg_r7_offline_validation.json")
    R7._w(out, rep)
    print(json.dumps(dict(status="offline validation written", path=out, pass_all=rep["pass_all"], checks={k: v["pass"] for k, v in rep["checks"].items()}),
                     ensure_ascii=False, indent=1))


def main_person_layout(run_id, persons, weeks, fmt, kw):
    """Layout 'person': one lane per (person, world) and all lanes run at the same time (each its own DB, lock, ledger).
    The first person's A lane is interrupted and resumed in a new process; its B lane gets the injected answers; the B0
    lanes replay the A answers of the same person."""
    t0 = time.time()
    pids = R7._demo_persons(persons)
    lanes = {}
    for p in pids:
        lanes.update({f"P{p:02d}a": dict(world="A", persons=[p]), f"P{p:02d}b": dict(world="B", persons=[p]),
                      f"P{p:02d}c": dict(world="B0", persons=[p])})
    R7.cmd_init(run_id, persons=persons, weeks=weeks, reasoner="mock", lanes=lanes, layout="person", answer_format=fmt)
    first = pids[0]
    a1, b1 = f"P{first:02d}a", f"P{first:02d}b"
    procs = {b1: _start_lane(run_id, b1, "mock", ("--inject", "1"))}
    for p in pids[1:]:
        for w in "ab":
            procs[f"P{p:02d}{w}"] = _start_lane(run_id, f"P{p:02d}{w}", "mock")
    logs = {"L1_part1": _subprocess_lane(run_id, a1, "mock", ("--max-steps", str((weeks - 1) // 2)))}
    logs["L1_part2"] = _subprocess_lane(run_id, a1, "mock")
    lane_logs = {k: _finish_lane(v, k) for k, v in procs.items()}
    reps = {f"P{p:02d}c": _start_lane(run_id, f"P{p:02d}c", "replay", ("--src", run_id, f"P{p:02d}a")) for p in pids}
    rlogs = {k: _finish_lane(v, k) for k, v in reps.items()}
    logs["L2"] = lane_logs[b1]
    logs["L3"] = dict(replay_identical=all(v["replay_identical"] for v in rlogs.values()), lanes=rlogs)
    logs["other_lanes"] = {k: v for k, v in lane_logs.items() if k != b1}
    aud = {lane: _subprocess_audit(run_id, lane) for lane in lanes}
    rep = report(run_id, logs, aud)
    rep["layout"] = "person"
    rep["seconds"] = round(time.time() - t0, 1)
    out = kw.get("out") or os.path.join(CAL, "fg_r7_offline_validation_person_layout.json")
    R7._w(out, rep)
    print(json.dumps(dict(status="offline validation written", path=out, pass_all=rep["pass_all"],
                          checks={k: v["pass"] for k, v in rep["checks"].items()}), ensure_ascii=False, indent=1))


def _subprocess_audit(run_id, lane):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "audit", run_id, lane], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0:
        raise RuntimeError(f"audit {lane} failed: {r.stdout[-2000:]} {r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ audit: DB read-back, SHACL, adherence reconcile
def audit(run_id: str, lane: str) -> dict:
    import behaviour_v2 as bv
    import fg_reset_engine as fe
    import fg_reset_shacl as fs
    from collections import Counter
    from datetime import datetime, timedelta
    from app.semantic import converter as cv
    from app.semantic.validation import validate_graph
    run = R7.Run(run_id)
    st = R7._load_state(run, lane)
    ledger = run.ledger(lane)
    db = R7._connect(run, lane)
    out = dict(lane=lane, persons={})
    try:
        tax = cv.build_taxonomy_graph(db)
        for person in st["done"]:
            user = R7._user(db, run, lane, person)
            hold = {}
            P, R = R7.simulate(run, lane, person, ledger, json.loads(json.dumps(st)), run.manifest["days"], hold)
            cutoff = datetime.fromisoformat(st["persisted"][str(person)]["until"])
            gen = Counter(r["table"] for r in R7._rows_between(hold["store"], None, cutoff) if r["table"] != "DayStatus")
            stats = dict(custom_exercises_created=[dict(sim="leg_extension", slug=s, id=None) for s in _custom_slugs(db, user)])
            rb = fs._read_back(db, user, stats)
            back = Counter(r["table"] for r in rb)
            asserted, _ = cv.build_user_graphs(db, user)
            g = cv.new_graph()
            g += tax
            g += asserted
            sh = validate_graph(g)
            # adherence of B items re-computed from the DB read-back equals the in-simulation evaluation
            store = bv.ObservedStore()
            for r in sorted(rb, key=lambda r: (r.get("started_at") or r.get("session_started_at") or r.get("eaten_at") or r.get("consumed_at")
                                               or r.get("sleep_start") or r.get("measured_at"), r.get("set_index") or 0)):
                row = {k: (datetime.fromisoformat(v) if isinstance(v, str) and k.endswith(("_at", "_start", "_end")) else v)
                       for k, v in r.items() if k != "table"}
                if r["table"] == "WorkoutSet":
                    row["performed_at"] = row.pop("session_started_at") + timedelta(seconds=row["set_index"])
                store.add(r["table"], row)
            mism, n_eval = 0, 0
            dec = {(d["week"], d["item_id"]): d for d in R["decisions"]}
            for ev in R["item_evaluations"]:
                wk = ev["week"]
                ws = bv.T0 + timedelta(days=7 * wk)
                if ws + timedelta(days=7) > cutoff:
                    continue
                e = ledger.get((person, wk, "guidance"))
                it = next((x for x in (e or {}).get("items") or [] if x["item_id"] == ev["item_id"]), None)
                d = dec.get((wk, ev["item_id"]))
                if it is None or d is None:
                    continue
                n_eval += 1
                e2 = fe.evaluate_item(it, d, store, ws, d.get("bw_ref", P["BW0"]))
                for k in ("status", "category", "y_pre", "target", "y"):
                    a, b = e2.get(k), ev.get(k)
                    if (abs((a or 0) - (b or 0)) > 1e-6) if isinstance(a, float) else a != b:
                        mism += 1
                        break
            out["persons"][str(person)] = dict(
                generated_before_cutoff=dict(gen), read_back=dict(back),
                counts_equal=all(gen.get(t, 0) == back.get(t, 0) for t in set(gen) | set(back)),
                shacl_conforms=sh["conforms"], shacl_violations=sh["violation_count"], adherence_evaluated=n_eval,
                adherence_mismatch=mism, agent_runs=_count(db, "agent_runs", user.id), recommendations=_count(db, "recommendations", user.id))
    finally:
        db.close()
    out["pass"] = bool(out["persons"]) and all(p["counts_equal"] and p["shacl_conforms"] and p["adherence_mismatch"] == 0
                                               for p in out["persons"].values())
    print(json.dumps(out, ensure_ascii=False, default=str))
    return out


def _custom_slugs(db, user):
    from sqlalchemy import select
    from app.models import Exercise
    return [e.slug for e in db.scalars(select(Exercise).where(Exercise.owner_user_id == user.id))]


def _count(db, table, uid):
    from sqlalchemy import text
    return int(db.execute(text(f"SELECT count(*) FROM {table} WHERE user_id = :u"), {"u": uid}).scalar())


# ------------------------------------------------------------------ what a reasoner can read
PRIVATE_MARKERS = ("lanes.json", "\"world\"", "traj_hash", "x0_hash", "S_bench", "S_squat", "S_deadlift", "\"FFM\"",
                   "smm_shape", "k_M", "alpha_P", "c_S", "n_std", "bw_ref", "WeekPlan", "plan_self", "sidecar", "B0")


def scan_reasoner_files(run_id: str) -> dict:
    """Every file under reasoner/<lane>/ (what a chat may read) is searched for markers of private simulator state
    (latent outcomes, hidden parameters, the world label, the private plan) and for other lanes' DB / folder names."""
    run = R7.Run(run_id)
    hits, files = [], 0
    for lane in run.manifest["lanes"]:
        others = [run.db_name(x) for x in run.manifest["lanes"] if x != lane] + [f"reasoner{os.sep}{x}" for x in run.manifest["lanes"] if x != lane]
        for root, _, fns in os.walk(run.lane_dir(lane)):
            if os.sep + "work" in root:
                continue
            for fn in fns:
                files += 1
                txt = open(os.path.join(root, fn), encoding="utf-8").read()
                for m in PRIVATE_MARKERS + tuple(others):
                    if m in txt:
                        hits.append(dict(lane=lane, file=os.path.relpath(os.path.join(root, fn), run.base), marker=m))
    return dict(files_scanned=files, hits=hits[:50], n_hits=len(hits), pass_=files > 0 and not hits)


# ------------------------------------------------------------------ report
def report(run_id, logs, aud) -> dict:
    import fg_r2_checks as c2
    import fg_reset_engine as fe
    from fgm import m03_analytics_response as m03
    run = R7.Run(run_id)
    res = R7.cmd_export(run_id)
    P = res["persons"]
    chk = {}
    pairs = [(p, d) for p, d in P.items() if {"A", "B", "B0"} <= set(d)]
    chk["all_persons_completed"] = dict(pass_=all(d[w]["status"] == "completed" for _, d in pairs for w in ("A", "B", "B0")) and
                                        len(pairs) == len(run.manifest["persons"]), persons=len(pairs))
    chk["same_initial_state_and_crn"] = dict(pass_=all(len({d[w]["x0_hash"] for w in ("A", "B", "B0")}) == 1 for _, d in pairs))
    chk["null_B0_equals_A_with_replayed_analytics"] = dict(
        pass_=all(d["A"]["traj_hash"] == d["B0"]["traj_hash"] for _, d in pairs) and logs["L3"]["replay_identical"],
        hashes={p: [d["A"]["traj_hash"], d["B0"]["traj_hash"]] for p, d in pairs}, replay_tool_outputs_identical=logs["L3"]["replay_identical"])
    chk["resume_in_new_process"] = dict(pass_=logs["L1_part1"].get("stopped_after", 0) > 0 and "done" in logs["L1_part2"],
                                        stopped_after_requests=logs["L1_part1"].get("stopped_after"))
    chk["B_differs_from_A_with_guidance"] = dict(pass_=any(d["A"]["traj_hash"] != d["B"]["traj_hash"] for _, d in pairs),
                                                 note="effect path open; no direction is checked")
    chk["guidance_reaches_M04"] = dict(pass_=all(len(d["B"]["decisions"]) > 0 for _, d in pairs) and all(len(d["A"]["decisions"]) == 0 for _, d in pairs),
                                       decisions_B={p: len(d["B"]["decisions"]) for p, d in pairs})
    chk["analytics_reaches_M03"] = dict(pass_=all(any(w.get("insight_status") == "valid" for w in d["A"]["weekly"]) for _, d in pairs),
                                        valid_weeks_A={p: sum(w.get("insight_status") == "valid" for w in d["A"]["weekly"]) for p, d in pairs})
    chk["energy_domain_ode"] = dict(pass_=all(d[w]["diag"]["max_energy_residual"] < 1e-6 and d[w]["diag"]["smm_le_ffm"] and d[w]["diag"]["failure"] is None
                                              for _, d in pairs for w in ("A", "B", "B0")),
                                    max_energy_residual=max(d[w]["diag"]["max_energy_residual"] for _, d in pairs for w in ("A", "B", "B0")))
    chk["no_future_leak_store"] = dict(pass_=all(d[w]["leak_max_seconds"] <= 0 for _, d in pairs for w in ("A", "B", "B0")),
                                       max=max(d[w]["leak_max_seconds"] for _, d in pairs for w in ("A", "B", "B0")))
    inj = logs["L2"]["injected"]
    want = {"foreign_request_id": "REJECTED_INVALID", "stale_input_hash": "REJECTED_INVALID", "schema_error": "REJECTED_INVALID",
            "number_not_in_data_then_revised": "REJECTED", "structured_differs_from_text_and_a1": "REJECTED",
            ("load_above_service_limit" if R7._answer_format(run) == C.FORMAT_COMPACT else "target_differs_from_prescription"): "REJECTED",
            "resubmit_after_consumption": "REJECTED_INVALID",
            "invalid_limit_closes_request": ["REJECTED_INVALID", "REJECTED_INVALID", "FAILED"]}
    got = {i["case"]: i["status"] for i in inj}
    chk["invalid_answers_refused_and_logged"] = dict(
        pass_=all(got.get(k) == v for k, v in want.items()) and got.get("failed_after_revision") == ["REJECTED", "FAILED"]
        and all(i["status"] == "REJECTED_INVALID" for i in inj if i["case"] == "resubmit_after_consumption"),
        cases=inj)
    led = {lane: run.ledger(lane) for lane in run.manifest["lanes"]}
    chk["each_answer_consumed_once"] = dict(pass_=all(len({e["request_id"] for e in L.values()}) == len(L) for L in led.values()),
                                            consumed={k: len(v) for k, v in led.items()})
    # scenario coverage and ontology / SPARQL use (tool evidence of every request)
    cov, tools = {}, {}
    for lane in run.manifest["lanes"]:
        rq = os.path.join(run.lane_dir(lane), "requests")
        for rid in os.listdir(rq):
            for e in R7._lines(os.path.join(rq, rid, "evidence.jsonl")):
                tools[e["tool"]] = tools.get(e["tool"], 0) + 1
                if e["tool"] == "run_scenario":
                    k = (e["output"] or {}).get("scenario_id")
                    cov.setdefault(k, {}).setdefault((e["output"] or {}).get("status"), 0)
                    cov[k][(e["output"] or {}).get("status")] += 1
    chk["scenarios_S01_S08_executed"] = dict(pass_=all(f"S0{i}" in cov for i in range(1, 9)), statuses=cov)
    chk["ontology_sparql_kg_tools_used"] = dict(pass_=all(tools.get(t, 0) > 0 for t in ("explore_ontology", "sparql_query", "extend_kg", "run_scenario")),
                                                tool_calls=tools)
    chk["db_shacl_reconcile"] = dict(pass_=all(a["pass"] for a in aud.values()), lanes=aud)
    chk["reasoner_files_hold_no_private_state"] = scan_reasoner_files(run_id)
    chk["lane_dbs_separate"] = dict(pass_=len(set(run.manifest["databases"].values())) == len(run.manifest["lanes"]),
                                    databases=list(run.manifest["databases"].values()))
    # frozen path: the mock provider passed explicitly gives the frozen trajectory; both interpreters agree with the reference
    sym, beh = fe.r6c4_reference("main", "E")
    Pp, _ = c2.setup(0, sym, beh, n=40)
    ref = json.load(open(os.path.join(CAL, "fg_r6c_final_pilot_demo.json"), encoding="utf-8"))["traj_hashes"]
    a = fe.simulate_world(Pp, 0, "A", sym, beh, c2.SEED, days=fe.DAYS)
    b = fe.simulate_world(Pp, 0, "A", sym, beh, c2.SEED, days=fe.DAYS, analytics_fn=m03.analytics_mock)
    chk["frozen_path_unchanged_backend_interpreter"] = dict(pass_=a["traj_hash"] == b["traj_hash"] == ref["0"]["A"],
                                                            default=a["traj_hash"], injected_mock=b["traj_hash"], reference=ref["0"]["A"])
    for v in chk.values():
        v["pass"] = bool(v.pop("pass_"))
    thr = []
    for lane, L in led.items():
        for e in L.values():
            thr.append(dict(lane=lane, phase=e["phase"], accepted=e["accepted"], revised=e.get("revised"), invalid=e.get("invalid"),
                            tool_calls=e.get("tool_calls"), seconds=e.get("seconds_open_to_close")))
    return dict(stage="FG-RESET-001-R7 PRELAUNCH offline validation", run=run.manifest, reasoner_note=
                "mock (deterministic fixture) and replay answers; NOT an LLM / Sonnet result; numbers below are technical checks only",
                checks=chk, pass_all=all(v["pass"] for v in chk.values()), drive_logs={k: {kk: vv for kk, vv in v.items() if kk != "responses"}
                                                                                  for k, v in logs.items()},
                requests=dict(total=len(thr), accepted=sum(t["accepted"] for t in thr), failed=sum(not t["accepted"] for t in thr),
                              revised=sum(bool(t["revised"]) for t in thr), mean_tool_calls=round(sum(t["tool_calls"] or 0 for t in thr) / max(1, len(thr)), 2),
                              mean_seconds_python_side=round(sum(t["seconds"] or 0 for t in thr) / max(1, len(thr)), 2)))


# ------------------------------------------------------------------ S01-S08 connection table (from the service registry)
def scenario_map() -> dict:
    sys.path.insert(0, R7.BACKEND)
    os.environ.setdefault("FITGRAPH_LLM_PROVIDER", "mock")
    from app.agent import plan as Pl
    from app.scenarios import registry as reg
    out = dict(source="FitGraph service app/scenarios/registry.py (read, not modified)", registry_version=reg.REGISTRY_VERSION,
               registry_fingerprint=reg.contract_fingerprint(), service=R7._git(os.path.dirname(R7.BACKEND)), scenarios={})
    for sid, s in reg.SCENARIOS.items():
        d = s.model_dump() if hasattr(s, "model_dump") else dict(s.__dict__)
        out["scenarios"][sid] = dict(
            title=d["title"], version=d["version"], status=d["status"], research_question=d["research_question"],
            input_parameters=[{k: p.get(k) for k in ("name", "kind", "required", "default", "min", "max", "description")} for p in d["allowed_parameters"]],
            minimum_records=Pl.NEEDS.get(sid), required_data=[f"{x['table']}.{x['column']}" for x in d["required_data"]],
            conditional_data=[f"{x['table']}.{x['column']}" for x in d["conditional_data"]],
            optional_data=[f"{x['table']}.{x['column']}" for x in d["optional_data"]], ontology_paths=d["ontology_paths"],
            analysis_unit=d["analysis_unit"], inclusion=d["inclusion"], exclusion=d["exclusion"], outputs=d["metrics"],
            statistical_contract=d["statistical_contract"], missingness=d["missingness"], terminal_objective=d["terminal_objective"],
            stopping_rules=[{k: r.get(k) for k in ("code", "condition", "status")} for r in d["stopping_rules"]],
            allowed_claims=d["allowed_claims"], prohibited_claims=d["prohibited_claims"], limitations=d["limitations"],
            guidance_usage=d["guidance_usage"], validation_tests=len(d["validation_suite"]), references=len(d.get("references") or []),
            known_gaps=d.get("known_gaps"), approval=d.get("approval"))
    R7._w(os.path.join(CAL, "fg_r7_scenario_map.json"), out)
    print(json.dumps(dict(status="written", scenarios=list(out["scenarios"]), registry=out["registry_version"]), ensure_ascii=False))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "lane":
        run_id, lane, mode = a[1], a[2], a[3]
        kw = dict(zip(a[4::2], a[5::2]))
        extra = a[4:]
        ms = int(extra[extra.index("--max-steps") + 1]) if "--max-steps" in extra else None
        src = (extra[extra.index("--src") + 1], extra[extra.index("--src") + 2]) if "--src" in extra else None
        log = drive_lane(run_id, lane, mode, ms, src, inject="--inject" in extra)
        print(json.dumps({k: v for k, v in log.items() if k != "responses"} | dict(n_responses=len(log["responses"])),
                         ensure_ascii=False, default=str))
    elif a[0] == "audit":
        audit(a[1], a[2])
    elif a[0] == "offline":
        main(a[1:], {})
    elif a[0] == "scan":
        r = scan_reasoner_files(a[1])
        print(json.dumps(r, ensure_ascii=False))
