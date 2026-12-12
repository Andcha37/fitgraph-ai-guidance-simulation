"""FG-RESET-001-R7 research runner: frozen R6-C4E human simulation x real FitGraph DB / ontology / scenarios, with the
Claude Code chat session (Sonnet) as the reasoner. Python never calls a model (no API, no CLI caller, no SDK).

Run with the FitGraph backend interpreter (it imports the service; R6-C4E trajectories are bit-identical to the
research interpreter, checked in the offline validation). The wrapper r7.ps1 in the repository root does this:

  .\\r7.ps1 preflight                       DB reachable? (starts the local research cluster on port 5433 if needed)
  .\\r7.ps1 init <run> [--persons N] [--weeks W] [--reasoner live|mock|replay] [--replay-from RUN]
                       [--layout lane|person] [--answer-format compact|full]
        layout person: one lane per (person, world), lanes P<pid>x / P<pid>y (world private); default lane (L1 / L2)
        answer-format compact (default): short structured answers rendered by a fixed template; full: agent-3.0 prose
  .\\r7.ps1 next <run> <lane>                simulate until the lane needs the reasoner; prints the open request
  .\\r7.ps1 show <run> <lane>                print the open request again (nothing changes)
  .\\r7.ps1 tool <run> <lane> <tool> <args>  run one FitGraph agent tool for the open request (args: JSON or a file)
  .\\r7.ps1 submit <run> <lane> <file>       validate the answer; accepted answers are consumed exactly once
  .\\r7.ps1 status <run>                     progress of every lane (no outcome is shown)
  .\\r7.ps1 export <run>                     results of finished persons -> sim/results.json (for fg_r7_stats.py)
  .\\r7.ps1 audit <run> <lane>               DB / SHACL / reconcile of a lane's finished persons
  .\\r7.ps1 scenario-map                     S01-S08 connection table -> calibration/fg_r7_scenario_map.json
  .\\r7.ps1 offline <run> ...                offline validation driver (mock / replay reasoner; never reported as LLM)
  .\\r7.ps1 purge <run>                      remove an offline test run (lane DBs + folder); live runs are refused
  .\\r7.ps1 unlock <run> <lane>              remove a stale lane lock after a crashed command

Layout (results/ is local, never committed):
  results/fg_r7/<run>/run.json                      manifest: config, SHAs, versions (no world label)
  results/fg_r7/<run>/reasoner/<lane>/...           what the reasoner of that lane may read: its requests only
  results/fg_r7/<run>/sim/...                       private: lane -> world, plans, references, latent results
Checkpoint = the lane ledger (append-only) + the lane DB. Every `next` re-simulates the person from day 0 with the
consumed answers (CRN, deterministic) and verifies each week's recorded rows against the stored hash, so a new chat
(or a crash) resumes exactly where the last consumed answer left off.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "results", "fg_r7")
BACKEND = os.environ.get("FITGRAPH_BACKEND_DIR", r"C:\Users\user\fitgraph\backend")
TZ = ZoneInfo("Asia/Seoul")

import fg_r7_contract as C  # noqa: E402


class Pending(Exception):
    """The simulation reached a point where the reasoner must answer (raised inside the providers)."""

    def __init__(self, phase, week, now, store, ps=None, I=None):
        super().__init__(f"{phase} week {week}")
        self.phase, self.week, self.now, self.store, self.ps, self.I = phase, week, now, store, ps, I


class IntegrityError(RuntimeError):
    pass


# ------------------------------------------------------------------ files
def _j(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class Run:
    def __init__(self, run_id: str):
        if not run_id.replace("_", "").replace("-", "").isalnum():
            raise SystemExit("run id: letters, digits, '-' and '_' only")
        self.id = run_id
        self.base = os.path.join(RUNS, run_id)
        self.manifest = _j(os.path.join(self.base, "run.json"))
        self.private = _j(os.path.join(self.base, "sim", "lanes.json"))

    def p(self, *a):
        return os.path.join(self.base, *a)

    def lane_dir(self, lane):
        return self.p("reasoner", lane)

    def state_path(self, lane):
        return self.p("sim", "state", f"{lane}.json")

    def ledger_path(self, lane):
        return self.p("sim", "ledger", f"{lane}.jsonl")

    def world(self, lane) -> str:
        return self.private["lanes"][lane]

    def db_name(self, lane) -> str:
        return f"fg_r7_{self.id}_{lane}".lower().replace("-", "_")[:63]

    def ledger(self, lane) -> dict:
        out = {}
        for e in _lines(self.ledger_path(lane)):
            out[(e["person"], e["week"], e["phase"])] = e
        return out


# ------------------------------------------------------------------ versions
def _git(path):
    import subprocess
    try:
        sha = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return dict(sha=sha, dirty=dirty)
    except Exception as e:  # noqa: BLE001
        return dict(sha=None, error=str(e))


def _service_versions():
    from app.agent import AGENT_VERSION, ontology_context
    from app.agent.runner import CHECKER_VERSION, PLANNER_PROMPT_VERSION
    from app.reasoning.contract import code_version
    from app.scenarios import registry
    onto = ontology_context.overview()
    return dict(agent=AGENT_VERSION, planner_prompt=PLANNER_PROMPT_VERSION, checker=CHECKER_VERSION,
                ontology_version=onto["ontology_version"], ontology_hash=onto["ontology_hash"],
                registry_version=registry.REGISTRY_VERSION, registry_fingerprint=registry.contract_fingerprint(),
                code_version=code_version())


# ------------------------------------------------------------------ service connection (one lane DB per process)
_CONNECTED = {}


def _connect(run: Run, lane: str):
    import fitgraph_adapter as fa
    name = run.db_name(lane)
    if _CONNECTED and _CONNECTED.get("name") != name:
        raise IntegrityError("one process serves one lane DB (the service graph cache is keyed by user id only)")
    if not _CONNECTED:
        url = fa._env_isolated(force_mock=True, db_name=name)       # API keys blanked: no model call is possible
        from app.core import db as dbmod
        dbmod.configure_engine(url)
        _CONNECTED.update(name=name, sf=dbmod.session_factory())
    return _CONNECTED["sf"]()


def _user(db, run: Run, lane: str, person: int, P=None):
    from sqlalchemy import select
    from app.models import User
    email = f"p{person:03d}@{run.db_name(lane)}.research.invalid"
    u = db.scalar(select(User).where(User.email == email))
    if u is None and P is not None:
        import fitgraph_adapter as fa
        from app.models.guidance import TrainingProfile
        u = fa.create_user(db, email)
        tr = P["traits"]
        db.add(TrainingProfile(user_id=u.id, goal="strength", experience_years=None, sessions_per_week=tr.n0,
                               session_minutes=60, equipment=["barbell", "dumbbell", "machine", "cable"],
                               excluded_exercise_ids=[], notes="artificial research person (R7)"))
        db.commit()
    return u


# ------------------------------------------------------------------ simulation (frozen R6-C4E)
def _engine():
    import fg_r2_checks as c2
    import fg_reset_engine as fe
    sym, beh = fe.r6c4_reference("main", "E")
    return c2, fe, sym, beh


def _demo_persons(n: int) -> list[int]:
    c2, fe, sym, beh = _engine()
    out = []
    for i in range(40):
        if len(out) >= n:
            break
        P, info = c2.setup(i, sym, beh, n=40)
        if P is not None:
            out.append(i)
    return out


def _row_ts(table, r):
    import behaviour_v2 as bv
    return r[bv.TS_FIELD[table]]


def _rows_between(store, a, b) -> list[dict]:
    out = []
    for t, rows in store.rows.items():
        for r in rows:
            ts = _row_ts(t, r)
            if (a is None or ts >= a) and ts < b:
                out.append(dict(table=t, **r))
    return out


def _wp_dict(ps) -> dict:
    return json.loads(json.dumps(dataclasses.asdict(ps), default=str))


def simulate(run: Run, lane: str, person: int, ledger: dict, state: dict, days: int, hold: dict | None = None):
    """Re-simulate one person in the lane's world from day 0 with the consumed answers. Raises Pending at the first
    week the reasoner has not answered yet; returns the M09 run manifest when the person is complete."""
    c2, fe, sym, beh = _engine()
    P, info = c2.setup(person, sym, beh, n=40)
    if P is None:
        raise IntegrityError(f"person {person} cannot be set up: {info}")
    world = run.world(lane)
    hashes = state.setdefault("week_hash", {}).setdefault(str(person), {})

    def analytics_fn(store, now, week, bw_ref):
        if hold is not None:
            hold["store"] = store
        if week == 0:
            return None, dict(source="fitgraph_r7_chat_reasoner", status="missing", sessions_4wk_mean=None, sleep_mean_h=None)
        h = C.sha(_rows_between(store, now - timedelta(days=7), now))
        if str(week) in hashes and hashes[str(week)] != h:
            raise IntegrityError(f"person {person} week {week}: re-simulated records differ from the persisted ones")
        e = ledger.get((person, week, "analytics"))
        if e is None:
            raise Pending("analytics", week, now, store)
        return dict(request_id=e["request_id"], accepted=e["accepted"]), e["I"]
    analytics_fn.source = f"fitgraph_r7_{run.manifest['reasoner']}"

    def guidance_fn(I_payload, store, now, week, ps):
        if world == "B0":                                   # null lane (offline validation): no Guidance at all
            return []
        e = ledger.get((person, week, "guidance"))
        if e is None:
            raise Pending("guidance", week, now, store, ps=ps)
        if e.get("ps_hash") and e["ps_hash"] != C.sha(_wp_dict(ps)):
            raise IntegrityError(f"person {person} week {week}: the self plan differs from the one the guidance was parsed with")
        return [dict(it) for it in e.get("items") or []]

    sim_world = "B" if world in ("B", "B0") else "A"
    R = fe.simulate_world(P, person, sim_world, sym, beh, c2.SEED, days=days, keep_events=True,
                          guidance_fn=guidance_fn if sim_world == "B" else None, analytics_fn=analytics_fn)
    return P, R


# ------------------------------------------------------------------ request building
def _evidence_path(run, lane, rid):
    return os.path.join(run.lane_dir(lane), "requests", rid, "evidence.jsonl")


def _req_path(run, lane, rid):
    return os.path.join(run.lane_dir(lane), "requests", rid, "request.json")


def _sidecar_path(run, lane, rid):
    return run.p("sim", "sidecar", lane, f"{rid}.json")


def _how_to_call(run, lane):
    return dict(tool=f".\\r7.ps1 tool {run.id} {lane} <tool_name> <args.json | 'JSON'>",
                submit=f".\\r7.ps1 submit {run.id} {lane} <answer.json>",
                workspace=os.path.join(run.lane_dir(lane), "work"),
                note="write argument / answer files only in `workspace`; read only this lane's requests folder")


def _shared(run, lane, db, user):
    """Ontology overview and reference (catalog, the user's exercise codes, muscle codes) as files of the lane."""
    from app.agent import ontology_context
    from app.agent import plan as Pl
    onto = ontology_context.overview()
    op = os.path.join(run.lane_dir(lane), "shared", f"ontology_{onto['ontology_hash'][:12]}.json")
    if not os.path.exists(op):
        _w(op, onto)
    ref = {"catalog": Pl.catalog(), "exercise_codes": Pl.exercise_slugs(db, user), "muscle_codes": Pl.muscle_codes(db)}
    rp = os.path.join(run.lane_dir(lane), "shared", f"reference_{C.sha(ref)[:12]}.json")
    if not os.path.exists(rp):
        _w(rp, ref)
    return op, onto["ontology_hash"], rp, C.sha(ref)


def _answer_format(run) -> str:
    return run.manifest.get("answer_format", C.FORMAT_FULL)      # runs made before the compact format are "full"


def _protocol(run, lane, phase):
    """The fixed part of every request of a phase: the service's instructions, schemas and tools + the research rules."""
    from app.agent import tools as T
    from app.agent.runner import ANALYST_INSTRUCTIONS, ANSWER_SCHEMA, GUIDANCE_SCHEMA
    if _answer_format(run) == C.FORMAT_COMPACT:
        ana = phase == "analytics"
        proto = dict(schema=C.SCHEMA, prompt_version=C.PROMPT_VERSION_COMPACT, phase=phase, answer_format_name=C.FORMAT_COMPACT,
                     instructions=ANALYST_INSTRUCTIONS, research_addendum=C.RESEARCH_ADDENDUM_COMPACT,
                     answer_format=("submit {\"answer\": <compact_schema>, \"research\": <research_schema>}" if ana else
                                    "submit {\"guidance\": <compact_schema: {\"targets\": [...]} or null>, \"research\": <research_schema>}"),
                     compact_schema=C.COMPACT_ANALYTICS_SCHEMA if ana else C.COMPACT_GUIDANCE_SCHEMA,
                     research_schema=C.RESEARCH_SCHEMA_COMPACT_ANALYTICS if ana else C.RESEARCH_SCHEMA_COMPACT_GUIDANCE,
                     target_kinds={k: dict(unit=v[0], exercise_required=v[2]) for k, v in C.TARGET_KINDS.items()},
                     rendering="Python renders your fields into the FitGraph answer / guidance with a fixed Korean template "
                               "(no model) and runs the service checks, the guidance parser and the frozen M03 / M04 on it",
                     tools=T.tools_for("C"), how_to_call_tools=_how_to_call(run, lane))
        h = C.sha(proto)
        p = os.path.join(run.lane_dir(lane), "shared", f"protocol_{phase}_{h[:12]}.json")
        if not os.path.exists(p):
            _w(p, proto)
        return p, h
    proto = dict(schema=C.SCHEMA, prompt_version=C.PROMPT_VERSION, phase=phase, instructions=ANALYST_INSTRUCTIONS,
                 research_addendum=C.RESEARCH_ADDENDUM,
                 answer_format=("submit {\"answer\": <answer_schema with guidance null>, \"research\": <research_schema>}"
                                if phase == "analytics" else
                                "submit {\"guidance\": <guidance_schema object or null>, \"research\": <research_schema>}"),
                 answer_schema=ANSWER_SCHEMA if phase == "analytics" else None,
                 guidance_schema=GUIDANCE_SCHEMA if phase == "guidance" else None,
                 research_schema=C.RESEARCH_SCHEMA_ANALYTICS if phase == "analytics" else C.RESEARCH_SCHEMA_GUIDANCE,
                 target_kinds={k: dict(unit=v[0], exercise_required=v[2]) for k, v in C.TARGET_KINDS.items()},
                 tools=T.tools_for("C"), how_to_call_tools=_how_to_call(run, lane))
    h = C.sha(proto)
    p = os.path.join(run.lane_dir(lane), "shared", f"protocol_{phase}_{h[:12]}.json")
    if not os.path.exists(p):
        _w(p, proto)
    return p, h


def _snapshot(db, user, today):
    """Evidence a1: the FitGraph Analytics page (build_training_evidence) and the service-computed M03 values."""
    import behaviour_v2 as bv
    from app.analytics.evidence_snapshot import build_training_evidence
    ev = build_training_evidence(db, user, today=today)
    ins = bv.insight_from_evidence(ev)
    an = ev.get("analyses") or {}
    weeks = (((an.get("training_volume") or {}).get("results") or {}).get("weeks")) or []
    # R7 mapping (pre-registered): weeks before the person started using FitGraph (bv.T0) are not weeks of the person's
    # history and are not averaged as 0 (the frozen mock provider's definition, behaviour_v2.mock_analytics n_weeks;
    # the legacy insight_from_evidence averaged them as 0, which biases the first weeks low)
    t0 = bv.T0.date().isoformat()
    complete = [w for w in weeks if not w.get("partial") and str(w.get("week_start")) >= t0]
    last = complete[-4:]
    if ins.get("status") in ("valid", "insufficient"):
        if last and any(w.get("has_records") for w in last):
            ins = dict(ins, status="valid", sessions_4wk_mean=float(sum(w.get("sessions") or 0 for w in last)) / len(last))
        else:
            ins = dict(ins, status="insufficient", sessions_4wk_mean=None)
    sl = ((an.get("sleep_records") or {}).get("results") or {}).get("sleep_avg_min_7d")
    out = {"source": "FitGraph Analytics page (app.analytics.evidence_snapshot.build_training_evidence), computed by the service",
           "weeks": [{"week_start": w.get("week_start"), "sessions": w.get("sessions"), "partial": bool(w.get("partial")),
                      "has_records": bool(w.get("has_records"))} for w in weeks],
           "sessions_per_week_4wk": round(ins["sessions_4wk_mean"], 2) if ins.get("sessions_4wk_mean") is not None else None,
           "sessions_complete_weeks_used": len(last), "weeks_counted_from": t0,
           "sleep_avg_min_7d": round(float(sl), 1) if sl is not None else None,
           "sleep_mean_h_7d": round(ins["sleep_mean_h"], 2) if ins.get("sleep_mean_h") is not None else None}
    private = dict(status=ins["status"], sessions_4wk_mean=ins.get("sessions_4wk_mean"), sleep_mean_h=ins.get("sleep_mean_h"))
    return out, private


def open_request(run: Run, lane: str, person: int, pend: Pending, state: dict, P) -> dict:
    """Persist the week's new records into the lane DB, prepare evidence and write the request (Python stops here)."""
    import guidance_parser as gp
    from app.agent import runner as Rn
    from app.agent import tools as T
    db = _connect(run, lane)
    try:
        user = _user(db, run, lane, person, P)
        now = pend.now
        cutoff = now.replace(tzinfo=TZ).isoformat()
        today = now.date()
        week = pend.week
        rid = C.request_id(run.id, lane, person, week, pend.phase)
        pers = state.setdefault("persisted", {}).setdefault(str(person), {"until": None})
        if pend.phase == "analytics":
            a = datetime.fromisoformat(pers["until"]) if pers["until"] else None
            rows = _rows_between(pend.store, a, now)
            if rows:
                import fitgraph_adapter as fa
                st = fa.add_rows(db, user, rows, custom_unmapped=True)
                pers.setdefault("stats", []).append(dict(week=week, rows=len(rows), written=st.get("written"),
                                                         dropped=st.get("dropped_unmapped_exercise"),
                                                         unhandled=st.get("unhandled_tables")))
            pers["until"] = now.isoformat()
            state["week_hash"].setdefault(str(person), {})[str(week)] = C.sha(_rows_between(pend.store, now - timedelta(days=7), now))
            db.refresh(user)
        # future-leak guard on the DB: nothing at or after the cutoff may be stored for this user
        from sqlalchemy import text
        mx = db.execute(text("SELECT max(t) FROM (SELECT max(started_at) t FROM workout_sessions WHERE user_id=:u UNION ALL "
                             "SELECT max(eaten_at) FROM meals WHERE user_id=:u UNION ALL SELECT max(sleep_end) FROM sleep_records "
                             "WHERE user_id=:u UNION ALL SELECT max(consumed_at) FROM caffeine_intakes WHERE user_id=:u UNION ALL "
                             "SELECT max(measured_at) FROM body_measurements WHERE user_id=:u) x"), {"u": user.id}).scalar()
        if mx is not None and mx >= now.replace(tzinfo=TZ):
            raise IntegrityError(f"future record in the DB ({mx}) for cutoff {cutoff}")
        op, ohash, rp, rhash = _shared(run, lane, db, user)
        task = {"task": "analyze", "question": C.ANALYSIS_QUESTION, "today": today.isoformat(), "access": T.ACCESS["C"],
                "guidance_requested": pend.phase == "guidance", "limits": Rn.LIMITS}
        ev_path = _evidence_path(run, lane, rid)
        if pend.phase == "analytics":
            a1, private = _snapshot(db, user, today)
            evidence = [dict(evidence_id=C.SNAPSHOT_ID, tool=C.SNAPSHOT_TOOL, arguments={}, output={"evidence_id": C.SNAPSHOT_ID, **a1})]
            prior = None
            side = dict(snapshot=private, a1=a1)
        else:
            arid = C.request_id(run.id, lane, person, week, "analytics")
            evidence = _lines(_evidence_path(run, lane, arid))
            acc = _j(os.path.join(run.lane_dir(lane), "requests", arid, "result.json"))
            prior = dict(analytics_request=arid, accepted_answer=acc["answer"])
            ref = gp.observed_reference(pend.store, now)
            side = dict(ps=_wp_dict(pend.ps), ps_hash=C.sha(_wp_dict(pend.ps)), ref=json.loads(json.dumps(ref, default=str)))
        if not os.path.exists(ev_path):
            for e in evidence:
                _append(ev_path, e)
        evidence = _lines(ev_path)
        versions = state["versions"]
        pp, phash = _protocol(run, lane, pend.phase)
        inp = dict(task=task, ontology_hash=ohash, reference_hash=rhash, protocol_hash=phash,
                   evidence=[C.sha(e["output"]) for e in evidence], data_version=user.data_version, versions=versions,
                   prior=C.sha(prior) if prior else None, phase=pend.phase)
        # only what changes per request is in the request; the fixed protocol / ontology / reference are shared files
        # named by their hash (read once per chat while the name is unchanged)
        req = dict(schema=C.SCHEMA, request_id=rid, phase=pend.phase, week=week, today=today.isoformat(),
                   evidence_cutoff=cutoff, input_hash=C.sha(inp), task=task, protocol_file=pp, ontology_file=op,
                   reference_file=rp, evidence_file=ev_path, evidence=[e["output"] for e in evidence], prior=prior,
                   versions_hash=C.sha(versions)[:12])
        _w(_req_path(run, lane, rid), req)
        _w(_sidecar_path(run, lane, rid), dict(person=person, week=week, phase=pend.phase, **side))
        state["open"] = dict(request_id=rid, person=person, week=week, phase=pend.phase, opened_at=time.time(),
                             revised=False, tools_closed=False, invalid=0, tool_calls=0, submissions=0)
        return req
    finally:
        db.close()


# ------------------------------------------------------------------ lane state
def _load_state(run, lane):
    st = _j(run.state_path(lane))
    if st is None:
        raise SystemExit(f"lane {lane} is not initialised in run {run.id}")
    return st


def _save_state(run, lane, st):
    _w(run.state_path(lane), st)


class _Lock:
    def __init__(self, run, lane):
        self.path = run.p("sim", "state", f"{lane}.lock")

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit(f"lane is locked by another command ({self.path}); if no command is running: unlock")
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *a):
        os.close(self.fd)
        os.remove(self.path)


# ------------------------------------------------------------------ commands
def person_lanes(run_id: str, pids: list[int], worlds=("A", "B")) -> dict:
    """Layout 'person': one lane per (person, world), so every lane is one independent job (own DB, lock, ledger).
    Lane names carry no world label: P<pid>x / P<pid>y, assigned to A / B privately by sha(run_id, pid)."""
    out = {}
    for p in pids:
        flip = int(C.sha([run_id, p])[:8], 16) % 2
        a, b = ("x", "y") if not flip else ("y", "x")
        for w in worlds:
            name = f"P{p:02d}{a}" if w == "A" else f"P{p:02d}{b}" if w == "B" else f"P{p:02d}{w.lower()}"
            out[name] = dict(world=w, persons=[p])
    return out


def cmd_init(run_id, persons=1, weeks=52, reasoner="live", replay_from=None, lanes=None, population="demo",
             layout="lane", answer_format=C.FORMAT_COMPACT):
    """layout 'lane' (L1 / L2, every person in turn in each lane) or 'person' (one lane per person and world).
    lanes: {lane: world} (all persons) or {lane: {"world": w, "persons": [...]}} to override the layout."""
    import fitgraph_adapter as fa
    if population != "demo":
        raise SystemExit("only the demo population (not KNHANES-derived) may be read by a chat reasoner (KNHANES stays local)")
    if reasoner not in ("live", "mock", "replay"):
        raise SystemExit("reasoner: live | mock | replay")
    if layout not in ("lane", "person") or answer_format not in (C.FORMAT_FULL, C.FORMAT_COMPACT):
        raise SystemExit("layout: lane | person; answer-format: compact | full")
    run = Run(run_id)
    if run.manifest is not None:
        raise SystemExit(f"run {run_id} exists (resume with next / status)")
    pids = _demo_persons(int(persons))
    if lanes is None and layout == "person":
        lanes = person_lanes(run_id, pids)
    if lanes is None:
        flip = int(C.sha(run_id)[:8], 16) % 2
        lanes = {"L1": "A" if not flip else "B", "L2": "B" if not flip else "A"}
    lane_persons = {k: (v["persons"] if isinstance(v, dict) else pids) for k, v in lanes.items()}
    lanes = {k: (v["world"] if isinstance(v, dict) else v) for k, v in lanes.items()}
    versions = dict(research=_git(ROOT), service=_git(os.path.dirname(BACKEND)), schema=C.SCHEMA,
                    prompt=C.PROMPT_VERSION_COMPACT if answer_format == C.FORMAT_COMPACT else C.PROMPT_VERSION)
    _w(run.p("sim", "lanes.json"), dict(lanes=lanes, note="private: lane -> world; never shown to a reasoner"))
    run.private = _j(run.p("sim", "lanes.json"))
    dbs = {}
    for lane in lanes:
        url = fa._env_isolated(force_mock=True, db_name=run.db_name(lane))
        dbs[lane] = fa._prepare_db(url, db_name=run.db_name(lane))
    versions["service_detail"] = _service_versions()
    for lane in lanes:
        _save_state(run, lane, dict(lane=lane, persons=lane_persons[lane], done=[], failed={}, open=None, week_hash={},
                                    persisted={}, versions=versions, counters={}))
        os.makedirs(os.path.join(run.lane_dir(lane), "work"), exist_ok=True)
    man = dict(run_id=run_id, created=datetime.now().isoformat(timespec="seconds"), reasoner=reasoner, replay_from=replay_from,
               population=population, persons=pids, weeks=int(weeks), days=7 * int(weeks), lanes=sorted(lanes),
               layout=layout, answer_format=answer_format,
               seed_note="CRN seed and person setup of the frozen R6-C4E demo pilot (fg_r2_checks.SEED, n=40)",
               model_label=_engine()[3].model_label, versions=versions, databases={k: v["database"] for k, v in dbs.items()},
               reasoner_note=("Claude Code chat session (the researcher selects the model); Python calls no model"
                              if reasoner == "live" else f"{reasoner} reasoner: offline validation only, NOT an LLM result"))
    _w(run.p("run.json"), man)
    print(json.dumps(dict(status="initialised", run=run_id, persons=pids, weeks=int(weeks), lanes=sorted(lanes),
                          reasoner=reasoner, layout=layout, answer_format=answer_format), ensure_ascii=False))


def _person_summary(run, lane, person, P, R, ledger):
    import fg_reset_physio as fp
    m = P["model"]
    days = {"d0": 0, "w4": 28, "w12": 84, "w26": 182, "w52": 364}
    traj = R["traj"]
    outs = {k: fp.outcomes(m, traj[d]) for k, d in days.items() if d < len(traj)}
    tr = P["traits"]
    led = [e for (p, _, _), e in ledger.items() if p == person]
    return dict(person=person, lane=lane, world=run.world(lane), status=R["status"], days_completed=R["days_completed"],
                traj_hash=R["traj_hash"], x0_hash=C.sha(P["x0"].tolist()), outcomes=outs,
                weekly=[{k: v for k, v in w.items() if k not in ("pid",)} for w in R["weekly"]],
                decisions=R["decisions"], item_evaluations=R["item_evaluations"], diag=R["diag"], integrity=R["integrity"],
                leak_max_seconds=R["leak_max_seconds"], provenance=R["provenance"],
                traits=dict(sex=tr.sex, age=tr.age, n0=tr.n0, lifts_done=list(tr.lifts_done)),
                inference=[{k: e.get(k) for k in ("request_id", "week", "phase", "accepted", "revised", "invalid", "tool_calls",
                                                  "seconds_open_to_close", "tools", "n_items", "status")} for e in led])


def cmd_next(run_id, lane, quiet=False):
    run = Run(run_id)
    with _Lock(run, lane):
        st = _load_state(run, lane)
        if st.get("open"):
            return _print_open(run, lane, st, quiet)
        ledger = run.ledger(lane)
        for person in st["persons"]:
            if person in st["done"] or str(person) in st["failed"]:
                continue
            hold = {}
            try:
                P, R = simulate(run, lane, person, ledger, st, run.manifest["days"], hold)
            except Pending as pend:
                c2, fe, sym, beh = _engine()
                P, _ = c2.setup(person, sym, beh, n=40)
                open_request(run, lane, person, pend, st, P)
                _save_state(run, lane, st)
                return _print_open(run, lane, st, quiet)
            if R["status"] == "completed":                  # the records of the last week complete the person's DB
                _persist_tail(run, lane, person, st, hold["store"], P, R)
            _w(run.p("sim", "persons", lane, f"p{person:03d}.json"), _person_summary(run, lane, person, P, R, ledger))
            if R["status"] != "completed":
                st["failed"][str(person)] = R["diag"].get("failure")
            else:
                st["done"].append(person)
            _save_state(run, lane, st)
        out = dict(status="DONE", run=run_id, lane=lane, persons_done=len(st["done"]), persons_failed=len(st["failed"]))
        if not quiet:
            print(json.dumps(out, ensure_ascii=False))
        return out


def _persist_tail(run, lane, person, st, store, P, R):
    import fitgraph_adapter as fa
    pers = st.setdefault("persisted", {}).setdefault(str(person), {"until": None})
    end = __import__("behaviour_v2").T0 + timedelta(days=R["days_completed"])
    a = datetime.fromisoformat(pers["until"]) if pers["until"] else None
    rows = _rows_between(store, a, end)
    db = _connect(run, lane)
    try:
        user = _user(db, run, lane, person, P)
        if rows:
            stt = fa.add_rows(db, user, rows, custom_unmapped=True)
            pers.setdefault("stats", []).append(dict(week="tail", rows=len(rows), written=stt.get("written"),
                                                     dropped=stt.get("dropped_unmapped_exercise")))
        pers["until"] = end.isoformat()
    finally:
        db.close()


def _print_open(run, lane, st, quiet=False):
    o = st["open"]
    rp = _req_path(run, lane, o["request_id"])
    out = dict(status="WAITING_FOR_REASONER", run=run.id, lane=lane, request_id=o["request_id"], phase=o["phase"],
               week=o["week"], request_file=rp, tools_open=not o["tools_closed"], revision_used=o["revised"],
               next_steps=["read request_file (and its ontology_file / reference_file / evidence)",
                           f".\\r7.ps1 tool {run.id} {lane} <tool> <args>  (as often as needed, within limits)",
                           f"write the answer JSON in the lane work folder; .\\r7.ps1 submit {run.id} {lane} <file>",
                           f"then .\\r7.ps1 next {run.id} {lane}"])
    if not quiet:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def _restore_session(db, user, today, evidence):
    from collections import Counter
    from app.agent import runner as Rn
    from app.agent import tools as T
    S = Rn.Session_(db, user, today, False, True)
    cnt = Counter()
    for e in evidence:
        S.evidence.append({k: e[k] for k in ("evidence_id", "tool", "arguments", "output")})
        if e["tool"] in S.PREFIX:
            cnt[e["tool"]] += 1
        if e["tool"] == "extend_kg" and (e["output"] or {}).get("status") == "added":
            again = T.extend_kg(S.rg, e["arguments"])
            if again.get("status") != "added":
                raise IntegrityError(f"KG extension {e['evidence_id']} could not be restored: {again}")
        if e["tool"] == "run_scenario" and e.get("step"):
            S.steps.append(dict(e["step"]))
    S.counts = dict(cnt)
    return S


TOOLS_C = {"explore_ontology", "sparql_query", "extend_kg", "run_scenario"}


def cmd_tool(run_id, lane, name, args_s):
    run = Run(run_id)
    with _Lock(run, lane):
        st = _load_state(run, lane)
        o = st.get("open")
        if not o:
            raise SystemExit("no open request in this lane (run next)")
        if o["tools_closed"]:
            print(json.dumps({"error": "tools are closed: the revision after a failed check takes no further tools"}))
            return None
        if name not in TOOLS_C:
            print(json.dumps({"error": f"tool {name!r} is not available (condition C tools: {sorted(TOOLS_C)})"}))
            return None
        args = json.load(open(args_s, encoding="utf-8")) if os.path.exists(args_s) else json.loads(args_s)
        db = _connect(run, lane)
        try:
            user = _user(db, run, lane, o["person"])
            req = _j(_req_path(run, lane, o["request_id"]))
            ev_path = _evidence_path(run, lane, o["request_id"])
            S = _restore_session(db, user, datetime.fromisoformat(req["today"]).date(), _lines(ev_path))
            t = time.perf_counter()
            n0 = len(S.steps)
            out = S.call(name, args)
            rec = dict(evidence_id=out.get("evidence_id"), tool=name, arguments=args, output=out,
                       seconds=round(time.perf_counter() - t, 2), at=time.time())
            if len(S.steps) > n0:
                rec["step"] = {k: v for k, v in S.steps[-1].items() if k != "env"}
            _append(ev_path, rec)
            o["tool_calls"] += 1
            _save_state(run, lane, st)
            print(json.dumps(out, ensure_ascii=False, default=str))
            return out
        finally:
            db.close()


def _accept_common(run, lane, st, o, entry):
    _append(run.ledger_path(lane), entry)
    st["open"] = None
    c = st.setdefault("counters", {})
    for k in ("accepted", "failed"):
        c[k] = c.get(k, 0) + (1 if entry["status"] == k else 0)
    _save_state(run, lane, st)


def cmd_submit(run_id, lane, path, response=None):
    """Validate one answer for the open request. Envelope / schema errors do not use the revision (at most MAX_INVALID);
    a failed service or research check sends the answer back once with the errors (no further tools); a second failure
    closes the request as failed (analytics: Insight error -> no reaction; guidance: withheld -> no item)."""
    import guidance_parser as gp
    import behaviour_v2 as bv
    from app.agent import runner as Rn
    from app.guidance import service as gsvc
    run = Run(run_id)
    with _Lock(run, lane):
        st = _load_state(run, lane)
        o = st.get("open")
        if not o:
            out = dict(status="REJECTED_INVALID", errors=["no open request in this lane (nothing to consume)"])
            print(json.dumps(out, ensure_ascii=False))
            return out
        req = _j(_req_path(run, lane, o["request_id"]))
        side = _j(_sidecar_path(run, lane, o["request_id"]))
        resp = response if response is not None else json.load(open(path, encoding="utf-8"))
        o["submissions"] += 1
        sub_dir = os.path.join(run.lane_dir(lane), "requests", o["request_id"], "submissions")
        _w(os.path.join(sub_dir, f"{o['submissions']:02d}.json"), resp)
        consumed = {e["request_id"] for e in run.ledger(lane).values()}
        research = resp.get("research") if isinstance(resp, dict) else None
        compact = _answer_format(run) == C.FORMAT_COMPACT
        errs = C.envelope_errors(research, req, consumed)
        if not errs and compact:
            ana = o["phase"] == "analytics"
            errs += C.schema_errors(research, C.RESEARCH_SCHEMA_COMPACT_ANALYTICS if ana else C.RESEARCH_SCHEMA_COMPACT_GUIDANCE, "$.research")
            extra_keys = sorted(set(resp) - {"research", "answer" if ana else "guidance"})
            if extra_keys:
                errs.append(f"$: unexpected {extra_keys} (compact format: {'answer' if ana else 'guidance'} and research only)")
            if ana:
                errs += C.schema_errors(resp.get("answer"), C.COMPACT_ANALYTICS_SCHEMA, "$.answer")
            else:
                if "guidance" not in resp:
                    errs.append("$: missing 'guidance' (null or {\"targets\": [...]})")
                se = C.schema_errors(resp.get("guidance"), C.COMPACT_GUIDANCE_SCHEMA, "$.guidance")
                errs += se or C.compact_guidance_errors(resp.get("guidance"))
            if not errs:                                  # fixed template -> the service objects the checks below read
                if ana:
                    ans_r, sm = C.render_analytics(resp["answer"])
                    research = dict(research, self_monitoring=sm)
                    resp = dict(resp, answer=ans_r, compact=resp["answer"])
                else:
                    g_r, tg = C.render_guidance(resp.get("guidance"))
                    research = dict(research, targets=tg)
                    resp = dict(resp, guidance=g_r, compact=resp.get("guidance"))
        elif not errs:
            errs += C.schema_errors(research, C.RESEARCH_SCHEMA_ANALYTICS if o["phase"] == "analytics" else C.RESEARCH_SCHEMA_GUIDANCE, "$.research")
            if o["phase"] == "analytics":
                errs += C.schema_errors(resp.get("answer"), Rn.ANSWER_SCHEMA, "$.answer")
                if isinstance(resp.get("answer"), dict) and resp["answer"].get("guidance") is not None:
                    errs.append("$.answer.guidance must be null in the analytics phase")
            else:
                errs += C.schema_errors(resp.get("guidance"), Rn.GUIDANCE_SCHEMA, "$.guidance")
        if errs:
            o["invalid"] += 1
            _append(run.p("sim", "errors", f"{lane}.jsonl"), dict(request_id=o["request_id"], kind="invalid", errors=errs, at=time.time()))
            if o["invalid"] >= C.MAX_INVALID:
                return _close_failed(run, lane, st, o, req, side, errs, "invalid_response_limit")
            _save_state(run, lane, st)
            out = dict(status="REJECTED_INVALID", errors=errs, invalid_left=C.MAX_INVALID - o["invalid"],
                       note="fix the envelope / schema and submit again (the revision is not used)")
            print(json.dumps(out, ensure_ascii=False, indent=1))
            return out
        db = _connect(run, lane)
        try:
            user = _user(db, run, lane, o["person"])
            today = datetime.fromisoformat(req["today"]).date()
            evidence = _lines(_evidence_path(run, lane, o["request_id"]))
            ids = {e["evidence_id"] for e in evidence}
            tools_of = {e["evidence_id"]: Rn.Session_.PREFIX.get(e["tool"], "t") for e in evidence}
            facts = {"question": C.ANALYSIS_QUESTION, "evidence": [e["output"] for e in evidence]}
            steps = [e["step"] for e in evidence if e.get("step")]
            if o["phase"] == "analytics":
                ans = dict(resp["answer"])
                chk = Rn.check_answer(ans, facts, ids, steps)
                errs = list(chk["errors"]) + C.analytics_research_errors(ans, research, side["a1"], ids, tools_of)
                extra = dict(check=chk)
            else:
                g = resp.get("guidance")
                gctx = Rn._guidance_context(db, user)
                gchk = Rn.check_guidance(g, facts, ids, gctx)
                known = all(ex.get("exercise") in gctx["visible"] for it in (g or {}).get("items") or []
                            for ex in it.get("exercises") or [])
                stored = gsvc.to_items(db, user, g) if g and known else []      # unknown codes: refused by the check above
                ps = bv.WeekPlan(**side["ps"])
                parsed, plog = gp.parse_items(stored, ps, side["ref"], o["week"])
                ev_out = {e["evidence_id"]: json.dumps(e["output"], ensure_ascii=False, default=str) for e in evidence}
                terr, agreed, diag = C.guidance_target_errors(g, research.get("targets") or [], parsed, plog, stored, ids,
                                                              ev_out, req["evidence_cutoff"], gp.SIM_TO_FG)
                errs = list(gchk["errors"]) + terr
                extra = dict(check=gchk, parsed=parsed, parse_log=plog, agreed=agreed, diag=diag, stored=stored)
            if errs:
                _append(run.p("sim", "errors", f"{lane}.jsonl"), dict(request_id=o["request_id"], kind="check", errors=errs,
                                                                     revised=o["revised"], at=time.time()))
                if not o["revised"]:
                    o["revised"], o["tools_closed"] = True, True
                    _save_state(run, lane, st)
                    out = dict(status="REJECTED", errors=errs,
                               note=Rn.REVISE_NOTE.format(errors="; ".join(errs)) + " Tools are closed for this request.")
                    print(json.dumps(out, ensure_ascii=False, indent=1))
                    return out
                return _close_failed(run, lane, st, o, req, side, errs, "check_failed_after_revision")
            # ---------------- accepted
            secs = round(time.time() - o["opened_at"], 1)
            base = dict(request_id=o["request_id"], person=o["person"], week=o["week"], phase=o["phase"], accepted=True,
                        status="accepted", revised=o["revised"], invalid=o["invalid"], tool_calls=o["tool_calls"],
                        seconds_open_to_close=secs, input_hash=req["input_hash"], consumed_at=time.time(),
                        tools=sorted({e["tool"] for e in evidence}), model_self_report=research.get("model_self_report"),
                        reasoner=run.manifest["reasoner"])
            if o["phase"] == "analytics":
                I = C.insight_for_m03(True, ans.get("status"), research, side["snapshot"])
                run_id_db = _log_agent_run(db, user, req, ans, evidence, run, extra["check"], secs, st["versions"])
                entry = dict(base, I=I, answer_status=ans.get("status"), agent_run_id=run_id_db,
                             cited=sorted({i for f in (ans.get("key_findings") or []) + (ans.get("factors") or [])
                                           for i in f.get("evidence") or []}),
                             scenarios=[s["scenario_id"] for s in steps],
                             sparql=sum(1 for e in evidence if e["tool"] == "sparql_query"),
                             ontology=sum(1 for e in evidence if e["tool"] == "explore_ontology"),
                             kg_ext=sum(1 for e in evidence if e["tool"] == "extend_kg"))
                _w(os.path.join(run.lane_dir(lane), "requests", o["request_id"], "result.json"),
                   dict(status="accepted", answer=ans, research=research, compact=resp.get("compact"),
                        answer_format=_answer_format(run)))
            else:
                rec_id = None
                if g and extra["stored"]:
                    rid_db = _log_agent_run(db, user, req, {"answer": None, "status": "answered", "guidance": g}, evidence,
                                            run, extra["check"], secs, st["versions"])
                    rec = gsvc.save_agent_guidance(db, user, dict(run_id=rid_db, question=C.ANALYSIS_QUESTION, condition="C",
                                                                  model=_model_label(run), provider=_provider(run),
                                                                  answer={"text": (req.get("prior") or {}).get("accepted_answer", {}).get("answer"),
                                                                          "key_findings": (req.get("prior") or {}).get("accepted_answer", {}).get("key_findings")},
                                                                  evidence=evidence, kg_extensions=[]), g, today)
                    rec_id = rec.id
                entry = dict(base, items=extra["agreed"], n_items=len(extra["agreed"]), parse_log=extra["parse_log"],
                             targets=research.get("targets"), recommendation_id=rec_id, ps_hash=side["ps_hash"],
                             guidance_status="made" if extra["agreed"] else ("none" if not g else "no_behavioural_target"))
                _w(os.path.join(run.lane_dir(lane), "requests", o["request_id"], "result.json"),
                   dict(status="accepted", guidance=g, research=research, compact=resp.get("compact"),
                        answer_format=_answer_format(run)))
            _accept_common(run, lane, st, o, entry)
            out = dict(status="ACCEPTED", request_id=o["request_id"], next=f".\\r7.ps1 next {run.id} {lane}")
            print(json.dumps(out, ensure_ascii=False))
            return out
        finally:
            db.close()


def _provider(run):
    return "claude_code_chat" if run.manifest["reasoner"] == "live" else f"r7_{run.manifest['reasoner']}"


def _model_label(run):
    return ("claude-code-chat-session (model chosen by the researcher)" if run.manifest["reasoner"] == "live"
            else f"r7-{run.manifest['reasoner']}-reasoner (offline, not an LLM)")


def _log_agent_run(db, user, req, ans, evidence, run, check, secs, versions):
    """Store the run like the service's AI Analytics history (AgentRun); usage is not measured in a chat session."""
    from app.agent import AGENT_VERSION
    from app.models import AgentRun
    v = versions["service_detail"]
    ar = AgentRun(user_id=user.id, question=C.ANALYSIS_QUESTION, condition="C", provider=_provider(run),
                  model=_model_label(run)[:80], status="ok" if ans.get("status") == "answered" else str(ans.get("status")),
                  plan_source="llm", plan=None, plan_hash=None,
                  validation={"evidence": [{k: e[k] for k in ("evidence_id", "tool", "arguments", "output")} for e in evidence],
                              "r7_request": req["request_id"], "phase": req["phase"]},
                  steps=[e["step"] for e in evidence if e.get("step")], answer_source=_provider(run),
                  ontology_hash=v["ontology_hash"], registry_version=v["registry_version"], agent_version=AGENT_VERSION,
                  code_version=v["code_version"], data_version=user.data_version, llm_calls=0, usage_measured=False,
                  estimated_cost_usd=0.0, latency_ms=secs * 1000.0, answer={**{k: ans.get(k) for k in ans}, "check": check},
                  reproducibility={"r7": versions, "input_hash": req["input_hash"]})
    db.add(ar)
    db.commit()
    return ar.id


def _close_failed(run, lane, st, o, req, side, errs, reason):
    base = dict(request_id=o["request_id"], person=o["person"], week=o["week"], phase=o["phase"], accepted=False,
                status="failed", reason=reason, errors=errs[:20], revised=o["revised"], invalid=o["invalid"],
                tool_calls=o["tool_calls"], seconds_open_to_close=round(time.time() - o["opened_at"], 1),
                input_hash=req["input_hash"], consumed_at=time.time(), reasoner=run.manifest["reasoner"])
    if o["phase"] == "analytics":
        entry = dict(base, I=C.insight_for_m03(False, None, None, side["snapshot"]))
    else:
        entry = dict(base, items=[], n_items=0, ps_hash=side["ps_hash"], guidance_status="withheld")
    _w(os.path.join(run.lane_dir(lane), "requests", o["request_id"], "result.json"), dict(status="failed", reason=reason, errors=errs))
    _accept_common(run, lane, st, o, entry)
    out = dict(status="FAILED", request_id=o["request_id"], reason=reason, errors=errs[:20],
               note="recorded as a failure of this week's reasoning (no behavioural effect); continue with next")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_status(run_id):
    run = Run(run_id)
    if run.manifest is None:
        raise SystemExit(f"no run {run_id}")
    out = dict(run=run_id, reasoner=run.manifest["reasoner"], weeks=run.manifest["weeks"], lanes={})
    for lane in run.manifest["lanes"]:
        st = _load_state(run, lane)
        led = run.ledger(lane)
        o = st.get("open")
        out["lanes"][lane] = dict(persons=len(st["persons"]), done=len(st["done"]), failed=len(st["failed"]),
                                  consumed=len(led), accepted=sum(1 for e in led.values() if e["accepted"]),
                                  failed_requests=sum(1 for e in led.values() if not e["accepted"]),
                                  open=dict(request_id=o["request_id"], phase=o["phase"], week=o["week"]) if o else None,
                                  locked=os.path.exists(run.p("sim", "state", f"{lane}.lock")))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_export(run_id):
    run = Run(run_id)
    res = dict(run=run.manifest, persons={})
    for lane in run.manifest["lanes"]:
        w = run.world(lane)
        for fn in sorted(os.listdir(run.p("sim", "persons", lane))) if os.path.isdir(run.p("sim", "persons", lane)) else []:
            d = _j(run.p("sim", "persons", lane, fn))
            res["persons"].setdefault(str(d["person"]), {})[w] = d
    _w(run.p("sim", "results.json"), res)
    print(json.dumps(dict(status="exported", path=run.p("sim", "results.json"), persons=len(res["persons"])), ensure_ascii=False))
    return res


def cmd_purge(run_id):
    """Remove an offline (mock / replay) test run: its lane DBs and its folder. A live run is never purged here."""
    import shutil
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url
    import fitgraph_adapter as fa
    run = Run(run_id)
    if run.manifest is None:
        raise SystemExit(f"no run {run_id}")
    if run.manifest["reasoner"] == "live":
        raise SystemExit("a live run is research data: it is not purged by this command")
    dropped = []
    for lane in run.manifest["lanes"]:
        url = make_url(fa._env_isolated(force_mock=True, db_name=run.db_name(lane)))
        eng = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with eng.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{run.db_name(lane)}" WITH (FORCE)'))
        eng.dispose()
        dropped.append(run.db_name(lane))
    shutil.rmtree(run.base)
    print(json.dumps(dict(status="purged", run=run_id, databases=dropped)))


def cmd_unlock(run_id, lane):
    p = Run(run_id).p("sim", "state", f"{lane}.lock")
    if os.path.exists(p):
        os.remove(p)
    print(json.dumps(dict(status="unlocked", lane=lane)))


def cmd_preflight():
    import socket
    s = socket.socket()
    s.settimeout(2)
    up = s.connect_ex(("127.0.0.1", 5433)) == 0
    s.close()
    if not up:
        import subprocess
        pg = r"C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe"
        fg = os.path.dirname(BACKEND)
        subprocess.Popen([pg, "-D", os.path.join(fg, ".pgdata"), "-o", "-p 5433 -c listen_addresses=localhost", "-l",
                          os.path.join(fg, ".pglog", "server.log"), "start"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        for _ in range(30):
            time.sleep(1)
            s = socket.socket()
            s.settimeout(1)
            up = s.connect_ex(("127.0.0.1", 5433)) == 0
            s.close()
            if up:
                break
    print(json.dumps(dict(db_port_5433=up)))
    return up


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, a = argv[0], argv[1:]
    kw = {}
    pos = []
    i = 0
    while i < len(a):
        if a[i].startswith("--"):
            kw[a[i][2:].replace("-", "_")] = a[i + 1]
            i += 2
        else:
            pos.append(a[i])
            i += 1
    if cmd == "init":
        cmd_init(pos[0], **kw)
    elif cmd == "next":
        cmd_next(pos[0], pos[1])
    elif cmd == "show":
        run = Run(pos[0])
        st = _load_state(run, pos[1])
        print(json.dumps(dict(status="no open request") if not st.get("open") else _print_open(run, pos[1], st, True), ensure_ascii=False, indent=1))
    elif cmd == "tool":
        cmd_tool(pos[0], pos[1], pos[2], pos[3])
    elif cmd == "submit":
        cmd_submit(pos[0], pos[1], pos[2])
    elif cmd == "status":
        cmd_status(pos[0])
    elif cmd == "export":
        cmd_export(pos[0])
    elif cmd == "unlock":
        cmd_unlock(pos[0], pos[1])
    elif cmd == "purge":
        cmd_purge(pos[0])
    elif cmd == "preflight":
        cmd_preflight()
    elif cmd == "audit":
        import fg_r7_offline as off
        off.audit(pos[0], pos[1])
    elif cmd == "scenario-map":
        import fg_r7_offline as off
        off.scenario_map()
    elif cmd == "offline":
        import fg_r7_offline as off
        off.main(pos, kw)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (Pending, IntegrityError) as e:
        print(json.dumps(dict(status="ERROR", error=f"{type(e).__name__}: {e}"), ensure_ascii=False))
        sys.exit(2)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  (reported to the session; the lane state is untouched by a failed command)
        print(json.dumps(dict(status="ERROR", error=f"{type(e).__name__}: {str(e)[:500]}",
                              trace=traceback.format_exc()[-1500:]), ensure_ascii=False))
        sys.exit(2)
