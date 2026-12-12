"""FG-P5-001b: adapter from simulator events to the real FitGraph Analytics / AI Guidance (isolated research DB).

Two steps, two interpreters (the FitGraph service code is only imported, never modified):

  1. export  (research interpreter):  py -3.13 fitgraph_adapter.py export [n_days]
     simulates one artificial pair (mid scenario) and writes the *recorded* events of both worlds to
     results/p5_001b/events.json.gz (local; artificial data only).
  2. ingest  (FitGraph backend venv): <backend>/.venv/Scripts/python.exe fitgraph_adapter.py ingest
     - uses an isolated database `fitgraph_research_sim` on the same server as FITGRAPH_TEST_DATABASE_URL
       (created if absent, schema dropped and re-migrated each run). The app DB and the test DB are never touched.
     - forces FITGRAPH_AGENT_PROVIDER=mock / FITGRAPH_LLM_PROVIDER=mock and blanks every API key: no paid call
       can be made from this script (no approval for paid calls exists yet).
     - maps events to ORM rows (WorkoutSession/Set, Meal, SleepRecord, CaffeineIntake, BodyMeasurement, DayStatus),
       runs the real Analytics (build_training_evidence, build_bundle) and checks
         R1  isolation (separate DB; FitGraph worktree clean = service not modified)
         R2  repeated call -> identical result; R2b two users with identical rows -> identical Analytics (ids stripped);
             R2c build_bundle repeat identical (ids, timestamps and the cache hit flag excluded)
         R3  mock provider, zero paid calls, cost = token estimate; R3b Guidance called for world B only
         R4  a mock run is NOT FitGraph integration (Gate 4 stays open).
     Output: results/p5_001b/adapter_report.json (local). Passwords/URLs are never printed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "p5_001b")
EVENTS = os.path.join(OUT, "events.json.gz")
BACKEND = os.environ.get("FITGRAPH_BACKEND_DIR", r"C:\Users\user\fitgraph\backend")
SIM_DB = "fitgraph_research_sim"
TZ = "Asia/Seoul"

# simulator exercise slug -> FitGraph taxonomy slug (None = no FitGraph exercise; dropped and counted, never forced)
SLUG_MAP = {
    "barbell_bench_press": "barbell_bench_press",
    "barbell_back_squat": "back_squat",
    "barbell_deadlift": "deadlift",
    "incline_dumbbell_press": "incline_dumbbell_press",
    "machine_chest_press": "chest_press_machine",
    "leg_press": "leg_press",
    "romanian_deadlift": "romanian_deadlift",
    "lat_pulldown": "lat_pulldown",
    "seated_cable_row": "seated_cable_row",
    "shoulder_press": "machine_shoulder_press",
    "leg_curl": "leg_curl",
    "leg_extension": None,          # no catalogue exercise: stored as the user's own custom exercise (CUSTOM_EXERCISES) when asked
    # FitGraph-only exercises reachable through Guidance "add exercise" targets (behaviour_v2.EXTRA_EXERCISES)
    **{k: k for k in ("dumbbell_bench_press", "incline_barbell_press", "dumbbell_shoulder_press", "overhead_press", "cable_fly",
                      "push_up", "lateral_raise", "pull_up", "barbell_row", "barbell_curl", "triceps_pushdown", "calf_raise", "plank")},
}

# FG-RESET-001-R1 (B5): exercises outside the FitGraph catalogue are created as the user's own exercise through FitGraph's
# own route function (app.api.routes.exercises.create_exercise), the app's supported path; never replaced by another exercise.
CUSTOM_EXERCISES = {
    "leg_extension": dict(canonical_name="Leg Extension", equipment="machine", load_basis="machine_stack", category_codes=["quads"]),
}


# ====================================================================== step 1: export (research interpreter)
def export(n_days: int = 84, seed: int = 20261207, person: int = 0) -> str:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import behaviour_v2 as bv
    import pilot_engine as pe

    opl = json.load(open(pe.OPL))["fits"]
    lat = json.load(open(pe.LAT))
    pop = pe.demo_population(max(person + 1, 2), seed)
    zr = pe.residual_ranks(pop, opl)
    cfg, bp = pe.PhysioConfig(tau_M=26.0), bv.params_for("mid")
    P, info = pe.setup_person(pop.iloc[person].to_dict(), person, cfg, bp, seed, zr[person], opl, lat)
    if P is None:
        raise SystemExit(f"person {person} failed setup: {info}")
    out = dict(seed=seed, person=person, n_days=n_days, t0=bv.T0.isoformat(), tz=TZ, scenario="mid", tau_M=26.0, worlds={})
    for w in ("A", "B"):
        r = pe.simulate_world(P, person, w, bp, cfg, seed, days=n_days, keep_events=True)
        rows = [e for e in r["event_rows"] if e["recorded"]]
        out["worlds"][w] = dict(rows=rows, traj_hash=r["traj_hash"], n_decisions=len(r["decisions"]))
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(EVENTS, "wt", encoding="utf-8") as f:
        json.dump(out, f, default=str)
    print("exported", {w: len(v["rows"]) for w, v in out["worlds"].items()}, "days", n_days)
    return EVENTS


# ====================================================================== step 2: ingest (FitGraph venv)
def _env_isolated(force_mock: bool = True, db_name: str | None = None) -> str:
    """Point the service at the isolated DB before any app import; returns the isolated URL (never printed).
    force_mock=True blanks every API key and forces the mock providers (no paid call possible). force_mock=False is
    used only by the approved live test (fitgraph_live_pilot.py), which wraps the provider in a hard budget cap."""
    if force_mock:
        for k in ("FITGRAPH_OPENAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            os.environ[k] = ""
        os.environ["FITGRAPH_AGENT_PROVIDER"] = "mock"
    os.environ["FITGRAPH_LLM_PROVIDER"] = "mock"
    sys.path.insert(0, BACKEND)
    from sqlalchemy.engine import make_url
    from app.core.config import get_settings

    st = get_settings()
    base = st.test_database_url or os.environ.get("FITGRAPH_TEST_DATABASE_URL")
    if not base:
        raise SystemExit("no FITGRAPH_TEST_DATABASE_URL to derive the research server from")
    u = make_url(base)
    db_name = db_name or SIM_DB                  # R7: one isolated DB per lane (default unchanged)
    # the operational DB: the service's configured URL, unless that URL was set by an earlier isolation (an inherited
    # environment of a parent research process), in which case the recorded original is used
    op = os.environ.get("FG_OPERATIONAL_DB") or make_url(st.database_url).database
    os.environ["FG_OPERATIONAL_DB"] = op
    for name in (op, u.database):
        if name == db_name:
            raise SystemExit("isolated DB name collides with an existing FitGraph DB")
    sim = u.set(database=db_name)
    os.environ["FITGRAPH_DATABASE_URL"] = sim.render_as_string(hide_password=False)
    get_settings.cache_clear()
    return os.environ["FITGRAPH_DATABASE_URL"]


def _prepare_db(url: str, db_name: str | None = None) -> dict:
    import subprocess
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    u = make_url(url)
    db_name = db_name or SIM_DB
    admin = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        exists = c.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), dict(n=db_name)).scalar() is not None
        if not exists:
            c.execute(text(f'CREATE DATABASE "{db_name}"'))
    admin.dispose()
    eng = create_engine(url)
    with eng.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    eng.dispose()
    r = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=BACKEND,
                       env={**os.environ, "FITGRAPH_MIGRATE_URL": url}, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("alembic failed (stderr suppressed: may contain the URL)")
    from app.core import db as dbmod

    dbmod.configure_engine(url)
    s = dbmod.session_factory()()
    from app.seed.taxonomy import seed_taxonomy

    seed_taxonomy(s)
    s.commit()
    s.close()
    return dict(created=not exists, database=db_name)


def _utc(iso):
    from datetime import UTC
    from zoneinfo import ZoneInfo

    d = iso if isinstance(iso, datetime) else datetime.fromisoformat(iso)
    if d.tzinfo is None:
        d = d.replace(tzinfo=ZoneInfo(TZ))
    return d.astimezone(UTC)


def create_user(db, email: str):
    """A new artificial user (any previous user with this email is deleted first)."""
    from sqlalchemy import select
    from app.core.security import hash_password
    from app.models import User

    old = db.scalar(select(User).where(User.email == email))
    if old:
        db.delete(old)
        db.flush()
    user = User(email=email, password_hash=hash_password("synthetic-not-for-login"), timezone=TZ, is_demo=True)
    db.add(user)
    db.flush()
    user.data_version = 0
    db.commit()
    return user


def persist_rows(db, rows: list[dict], email: str, custom_unmapped: bool = False) -> tuple:
    """Write recorded simulator rows for a new artificial user. Returns (user, mapping stats)."""
    user = create_user(db, email)
    return user, add_rows(db, user, rows, custom_unmapped)


def add_rows(db, user, rows: list[dict], custom_unmapped: bool = False) -> dict:
    """Append recorded simulator event rows (dicts with 'table' and ISO or datetime timestamps) for `user`.
    custom_unmapped: create CUSTOM_EXERCISES as the user's own exercises (FitGraph route function) instead of dropping."""
    from sqlalchemy import select
    from app.models import (BodyMeasurement, CaffeineIntake, Exercise, Meal, SleepRecord, WorkoutSession, WorkoutSet)

    syn = dict(source_type="synthetic", is_synthetic=True)
    ex = {e.slug: e for e in db.scalars(select(Exercise).where(Exercise.owner_user_id.is_(None)))}
    stats = dict(rows_in=len(rows), written={}, dropped_unmapped_exercise=0, custom_exercises_created=[], sets_by_exercise_source={})
    custom = {}
    if custom_unmapped:
        from app.api.routes.exercises import create_exercise
        from app.schemas import ExerciseCreate
        need = {r["exercise"] for r in rows if r["table"] == "WorkoutSet" and SLUG_MAP.get(r["exercise"]) is None and r["exercise"] in CUSTOM_EXERCISES}
        for k in sorted(need):
            # R7 (rows persisted week by week): the user's own exercise created by an earlier batch is reused
            have = db.scalar(select(Exercise).where(Exercise.owner_user_id == user.id,
                                                    Exercise.canonical_name == CUSTOM_EXERCISES[k]["canonical_name"]))
            if have is not None:
                custom[k] = have
                continue
            out = create_exercise(ExerciseCreate(**CUSTOM_EXERCISES[k]), db, user)
            custom[k] = db.get(Exercise, out.id)
            stats["custom_exercises_created"].append(dict(sim=k, slug=custom[k].slug, id=custom[k].id))
    sessions = []          # (start_utc, session_obj)
    cur = None

    def bump(t):
        stats["written"][t] = stats["written"].get(t, 0) + 1

    def _ts(r):
        v = (r.get("started_at") or r.get("performed_at") or r.get("eaten_at") or r.get("consumed_at") or r.get("sleep_start")
             or r.get("measured_at") or "")
        return v.isoformat() if isinstance(v, datetime) else v

    for r in sorted(rows, key=_ts):
        t = r["table"]
        if t == "WorkoutSession":
            cur = WorkoutSession(user_id=user.id, started_at=_utc(r["started_at"]), ended_at=None, session_type="resistance", **syn)
            db.add(cur)
            sessions.append(cur)
            bump(t)
        elif t == "WorkoutSet":
            slug = SLUG_MAP.get(r["exercise"])
            if slug is not None and slug in ex:
                ex_obj, src = ex[slug], "catalogue"
            elif r["exercise"] in custom:
                ex_obj, src = custom[r["exercise"]], "user_custom"
            else:
                stats["dropped_unmapped_exercise"] += 1
                continue
            stats["sets_by_exercise_source"][src] = stats["sets_by_exercise_source"].get(src, 0) + 1
            at = _utc(r["performed_at"])
            if cur is None or at < cur.started_at:
                raise ValueError("set before its session (time order)")
            db.add(WorkoutSet(session=cur, exercise_id=ex_obj.id, set_index=int(r["set_index"]),
                              weight_kg=(float(r["weight_kg"]) if r["weight_kg"] else None),
                              reps=int(r["reps"]), rir=(int(r["rir"]) if r.get("rir") is not None else None), rest_seconds=int(r["rest_seconds"]), set_type=r["set_type"], **syn))
            cur.ended_at = max(cur.ended_at or at, at)
            bump(t)
        elif t == "Meal":
            db.add(Meal(user_id=user.id, eaten_at=_utc(r["eaten_at"]), energy_kcal=r["energy_kcal"], protein_g=r["protein_g"],
                        carbs_g=r["carbs_g"], fat_g=r["fat_g"], nutrient_source=r.get("nutrient_source", "estimate"), **syn, is_estimated=True))
            bump(t)
        elif t == "CaffeineIntake":
            db.add(CaffeineIntake(user_id=user.id, consumed_at=_utc(r["consumed_at"]), kind=r["kind"], caffeine_mg=r["caffeine_mg"],
                                  **syn, is_estimated=True))
            bump(t)
        elif t == "SleepRecord":
            db.add(SleepRecord(user_id=user.id, sleep_start=_utc(r["sleep_start"]), sleep_end=_utc(r["sleep_end"]),
                               total_sleep_min=r.get("total_sleep_min"), method=r.get("method", "app"), **syn))
            bump(t)
        elif t == "BodyMeasurement":
            w = float(r["weight_kg"])
            fk = r.get("body_fat_kg")
            db.add(BodyMeasurement(user_id=user.id, measured_at=_utc(r["measured_at"]), weight_kg=w, skeletal_muscle_kg=r.get("skeletal_muscle_kg"),
                                   body_fat_kg=fk, body_fat_pct=(round(100 * fk / w, 1) if fk is not None and 0 <= fk <= w else None),
                                   measurement_method=r.get("measurement_method", "bia"), **syn))
            bump(t)
        else:
            stats.setdefault("unhandled_tables", {}).setdefault(t, 0)
            stats["unhandled_tables"][t] += 1
    for s in sessions:              # a session whose every set was dropped keeps ended_at = started_at
        s.ended_at = s.ended_at or s.started_at
    user.data_version = (user.data_version or 0) + 1
    db.commit()
    return stats


_ID_KEYS = {"user_id", "id", "session_id", "set_id", "record_id", "run_id", "snapshot_id", "generated_at", "created_at",
            "computed_at", "cache_key", "cache", "record_ids", "source_ids", "ids", "latency_ms", "elapsed_ms"}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in sorted(o.items())
                if k not in _ID_KEYS and not k.endswith(("_id", "_ids", "_at"))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _h(o, strip=False) -> str:
    return hashlib.sha256(json.dumps(_strip(o) if strip else o, sort_keys=True, default=str).encode()).hexdigest()[:16]


def ingest() -> dict:
    url = _env_isolated()
    with gzip.open(EVENTS, "rt", encoding="utf-8") as f:
        ev = json.load(f)
    rep = dict(stage="FG-P5-001b", provider="mock (forced; API keys blanked)", paid_llm_calls=0, db=None)
    rep["db"] = _prepare_db(url)
    import subprocess
    svc = subprocess.run(["git", "-C", BACKEND, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    rep["R1_isolation"] = dict(database=SIM_DB, differs_from_service_and_test_db=True, service_worktree_clean=(svc == ""),
                               pass_=(svc == ""))
    rep["R3_cost"] = dict(provider="mock", paid_calls=0, pass_=True)
    from app.core.db import session_factory
    from app.analytics.evidence_snapshot import build_training_evidence
    from app.scenarios.bundle import build_bundle

    t0 = datetime.fromisoformat(ev["t0"])
    today = (t0 + timedelta(days=ev["n_days"])).date()         # decision time: Monday after the exported history
    rep["decision_date"] = today.isoformat()
    db = session_factory()()
    users, maps = {}, {}
    # identical history twice (R1); worlds A and B as recorded
    for key, rows in (("A", ev["worlds"]["A"]["rows"]), ("A_copy", ev["worlds"]["A"]["rows"]), ("B", ev["worlds"]["B"]["rows"])):
        users[key], maps[key] = persist_rows(db, rows, f"sim-p{ev['person']:03d}-{key.lower()}@research.invalid")
    rep["mapping"] = maps
    evid, evid2 = {}, {}
    for key, u in users.items():
        evid[key] = build_training_evidence(db, u, today=today)
        evid2[key] = build_training_evidence(db, u, today=today)
    rep["R2b_same_history_two_users"] = dict(hash_A=_h(evid["A"], True), hash_A_copy=_h(evid["A_copy"], True),
                                                 pass_=_h(evid["A"], True) == _h(evid["A_copy"], True))
    rep["R2_repeat_identical"] = dict(pass_=all(_h(evid[k]) == _h(evid2[k]) for k in users))
    b1 = build_bundle(db, users["A"], today=today)
    b2 = build_bundle(db, users["A"], today=today)
    rep["R2c_bundle_repeat_identical"] = dict(pass_=_h(b1, True) == _h(b2, True), excluded="ids, *_at timestamps, cache hit/miss flag", bundle_keys=sorted(b1.keys())[:30])
    rep["analytics_A_vs_B_differ"] = _h(evid["A"], True) != _h(evid["B"], True)
    rep["evidence_top_keys"] = sorted(evid["A"].keys())
    # R3: Guidance only for world B, via the real agent runner with the mock provider
    from app.agent.runner import run_agent
    from app.guidance.service import DEFAULT_REQUEST

    calls = {"A": 0, "B": 0}
    out = run_agent(db, users["B"], DEFAULT_REQUEST, today=today, guidance=True)
    calls["B"] += 1
    g = out.get("guidance") or {}
    items = []
    if g.get("recommendation_id"):
        from app.models import Recommendation

        rec = db.get(Recommendation, g["recommendation_id"])
        items = list(rec.items or [])
    rep["R3b_guidance_B_only"] = dict(calls=calls, pass_=calls["A"] == 0 and calls["B"] == 1, agent_status=out.get("status"),
                                     guidance_status=g.get("status"), errors=g.get("errors"), n_items=len(items),
                                     item_fields=sorted({k for it in items for k in it.keys()}),
                                     item_domains=sorted({str(it.get("domain") or it.get("target") or it.get("kind")) for it in items}))
    rep["guidance_items_sample"] = items[:6]
    us = out.get("usage") or {}
    rep["usage_mock"] = dict(llm_calls=us.get("llm_calls"), totals=us.get("totals"), estimated_cost_usd=us.get("estimated_cost_usd"),
                             basis="mock provider: estimated tokens priced as gpt-6.1-terra standard; not an invoice, not a measurement")
    rep["R4_gate4"] = dict(gate4="NOT PASSED", reason="Guidance came from the mock provider; real-model output and "
                                                                         "its parsing into K/J were not exercised (no paid-call approval)")
    db.close()
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "adapter_report.json"), "w"), indent=2, default=str)
    show = {k: v for k, v in rep.items() if k not in ("guidance_items_sample", "evidence_top_keys")}
    print(json.dumps(show, indent=1, default=str)[:6000])
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export(*(int(a) for a in sys.argv[2:]))
    elif cmd == "ingest":
        ingest()
    else:
        raise SystemExit(__doc__)
