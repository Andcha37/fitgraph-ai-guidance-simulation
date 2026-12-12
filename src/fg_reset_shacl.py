"""FG-RESET-001 check B5: recorded events of the reference engine against FitGraph DB constraints and SHACL shapes.

Two steps, two interpreters (FitGraph service code is imported only, never modified; isolated DB `fitgraph_research_sim`):
  1. export   py -3.13 fg_reset_shacl.py export [days]
     one technical-fixture pair (person 0, demo population); recorded rows of A and B -> results/fg_reset/events.json.gz
  2. validate <backend>/.venv/Scripts/python.exe fg_reset_shacl.py validate
     inserts the rows (DB CHECK / NOT NULL constraints act on commit), then validates taxonomy + asserted user graph
     with FitGraph's own converter and shapes (app.semantic.converter.build_user_graphs / validation.validate_graph),
     exactly as the service's UserKG.shacl() does. Mock providers forced; no paid call. Output results/fg_reset/shacl.json.
R1: exercises outside the catalogue (leg_extension) are stored as the user's own exercise through FitGraph's route function;
every table is reconciled (generated / written / read back from the DB / unsupported / failed). PASS needs every generated row
written and read back, 0 unsupported, 0 failed and 0 SHACL violations; otherwise PARTIAL (rows missing) or FAIL.
"""
from __future__ import annotations

import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "fg_reset")
EVENTS = os.path.join(OUT, "events.json.gz")
sys.path.insert(0, HERE)


def export(days: int = 84, seed: int = 20261207, person: int = 0, form: str = "r1") -> None:
    import fg_reset_engine as fe
    import fg_reset_checks as fc
    import nutrition_joint as nj
    import pilot_engine as pe
    opl = json.load(open(fe.OPL))["fits"]
    pop = pe.demo_population(max(person + 1, 2) if form == "r1" else 40, seed)
    if form in ("r2", "r4", "r5", "r5r", "s1", "s2", "r6c", "r6c4e"):  # R2 / R4 / R5 / R5r / S1 / S2 reference parameters; first person whose pi_0 includes all three lifts
        sym, beh = (fe.r2_reference() if form == "r2" else fe.r4_reference() if form == "r4" else fe.r5_reference() if form == "r5"
                    else fe.r5r_reference() if form == "r5r" else fe.s1_reference() if form == "s1" else fe.r6c_reference() if form == "r6c" else fe.r6c4_reference("main", "E") if form == "r6c4e" else fe.s2_reference())
        for person in range(len(pop)):
            P, info = fe.setup_person(pop.iloc[person].to_dict(), person, seed, sym, opl, nj.demo_params(), beh)
            if P is not None and len(P["traits"].lifts_done) == 3:
                break
    else:
        sym, beh = fc.fixtures()
        P, info = fe.setup_person(pop.iloc[person].to_dict(), person, seed, sym, opl, nj.demo_params())
    out = dict(seed=seed, person=person, n_days=days, fixture_label=sym.fixture_label, form=form,
               model_label=fe.run_gate(sym, beh).get("model_label"), worlds={})
    import behaviour_v2 as bv
    for w in ("A", "B"):
        items = []                       # R4: the Guidance items as emitted (conditions kept) for the DB reconciliation

        def g(I, store, now, week, ps, items=items):
            its = bv.mock_guidance(I, P["traits"], week, bv.CRN(seed, person), P["bp"], P["BW0"])
            items.extend(dict(it, week=week, week_start=now.isoformat()) for it in its)
            return its
        r = fe.simulate_world(P, person, w, sym, beh, seed, days=days, keep_events=True, guidance_fn=g if form in ("r4", "r5", "r5r", "s1", "s2", "r6c", "r6c4e") else None)
        out["worlds"][w] = dict(rows=r["event_rows"], traj_hash=r["traj_hash"])
        if form in ("r4", "r5", "r5r", "s1", "s2", "r6c", "r6c4e"):
            out["worlds"][w].update(items=items, decisions=r["decisions"], evaluations=r["item_evaluations"], status=r["status"],
                                    days_completed=r["days_completed"], nut_rules=[u["nut_rule"] for u in r["u_log"]], BW0=P["BW0"])
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(EVENTS, "wt", encoding="utf-8") as f:
        json.dump(out, f, default=str)
    print("exported", {w: len(v["rows"]) for w, v in out["worlds"].items()})


def _read_back(db, user, stats) -> list[dict]:
    """R4: rows read back from the FitGraph DB as simulator event rows (local naive time, simulator exercise slug)."""
    from zoneinfo import ZoneInfo
    import fitgraph_adapter as fa
    from sqlalchemy import select
    from app.models import BodyMeasurement, CaffeineIntake, Exercise, Meal, SleepRecord, WorkoutSession, WorkoutSet
    tz = ZoneInfo(fa.TZ)
    loc = lambda d: d.astimezone(tz).replace(tzinfo=None).isoformat() if d is not None else None
    inv = {v: k for k, v in fa.SLUG_MAP.items() if v is not None}
    inv.update({c["slug"]: c["sim"] for c in stats["custom_exercises_created"]})
    slug = {e.id: e.slug for e in db.scalars(select(Exercise))}
    out = []
    for s in db.scalars(select(WorkoutSession).where(WorkoutSession.user_id == user.id)):
        out.append(dict(table="WorkoutSession", started_at=loc(s.started_at)))
    for s in db.scalars(select(WorkoutSet).join(WorkoutSession).where(WorkoutSession.user_id == user.id)):
        out.append(dict(table="WorkoutSet", performed_at=None, session_started_at=loc(s.session.started_at), exercise=inv.get(slug[s.exercise_id], slug[s.exercise_id]),
                        set_index=s.set_index, weight_kg=s.weight_kg, reps=s.reps, rir=s.rir, rest_seconds=s.rest_seconds, set_type=s.set_type))
    for m in db.scalars(select(Meal).where(Meal.user_id == user.id)):
        out.append(dict(table="Meal", eaten_at=loc(m.eaten_at), energy_kcal=m.energy_kcal, carbs_g=m.carbs_g, protein_g=m.protein_g, fat_g=m.fat_g))
    for c in db.scalars(select(CaffeineIntake).where(CaffeineIntake.user_id == user.id)):
        out.append(dict(table="CaffeineIntake", consumed_at=loc(c.consumed_at), caffeine_mg=c.caffeine_mg))
    for r in db.scalars(select(SleepRecord).where(SleepRecord.user_id == user.id)):
        out.append(dict(table="SleepRecord", sleep_start=loc(r.sleep_start), sleep_end=loc(r.sleep_end), total_sleep_min=r.total_sleep_min))
    for b in db.scalars(select(BodyMeasurement).where(BodyMeasurement.user_id == user.id)):
        out.append(dict(table="BodyMeasurement", measured_at=loc(b.measured_at), weight_kg=b.weight_kg))
    return out


def reconcile() -> dict:
    """R4 (research interpreter): Guidance conditions kept to the nutrition rule, and adherence re-computed from the rows READ BACK
    from the FitGraph DB equals the in-simulation evaluation. WorkoutSet has no stored time in FitGraph (set order within its
    session), so sets are placed in their session in set order for the evaluation (only the day of a set is used)."""
    from datetime import datetime, timedelta
    import behaviour_v2 as bv
    import fg_reset_engine as fe
    with gzip.open(EVENTS, "rt", encoding="utf-8") as f:
        ev = json.load(f)
    with gzip.open(os.path.join(OUT, "readback.json.gz"), "rt", encoding="utf-8") as f:
        rb = json.load(f)
    rep = dict(check="R4 DB reconciliation", form=ev.get("form"))
    for w in ("A", "B"):
        W = ev["worlds"][w]
        store = bv.ObservedStore()
        k = 0
        for r in sorted(rb[w], key=lambda r: (r.get("started_at") or r.get("session_started_at") or r.get("eaten_at") or r.get("consumed_at")
                                              or r.get("sleep_start") or r.get("measured_at"), r.get("set_index") or 0)):
            row = {kk: (datetime.fromisoformat(v) if isinstance(v, str) and kk.endswith(("_at", "_start", "_end")) else v) for kk, v in r.items() if kk != "table"}
            if r["table"] == "WorkoutSet":
                row["performed_at"] = row.pop("session_started_at") + timedelta(seconds=row["set_index"])
            store.add(r["table"], row)
        ev_db = []
        for it in W.get("items", []):
            dec = next(d for d in W["decisions"] if d["item_id"] == it["item_id"])
            if W["status"] == "completed" or datetime.fromisoformat(it["week_start"]) + timedelta(days=7) <= bv.T0 + timedelta(days=W["days_completed"]):
                ev_db.append(fe.evaluate_item(it, dec, store, datetime.fromisoformat(it["week_start"]), dec.get("bw_ref", W["BW0"])))   # R6-C C2
        sim = {e["item_id"]: e for e in W.get("evaluations", [])}
        keys = ("status", "category", "y_pre", "target", "y")
        mism = [dict(item_id=e["item_id"], db={k: e.get(k) for k in keys}, sim={k: sim[e["item_id"]].get(k) for k in keys})
                for e in ev_db if e["item_id"] in sim and any((abs((e.get(k) or 0) - (sim[e["item_id"]].get(k) or 0)) > 1e-6)
                                                               if isinstance(e.get(k), float) else e.get(k) != sim[e["item_id"]].get(k) for k in keys)]
        prot_items = [(it, next(d for d in W["decisions"] if d["item_id"] == it["item_id"])) for it in W.get("items", []) if it["target_var"] == "protein_g_per_kg"]
        rules = sorted({r for r in W.get("nut_rules", []) if r})
        rep[w] = dict(items=len(W.get("items", [])), evaluations_sim=len(sim), evaluations_from_db=len(ev_db), mismatches=mism[:10],
                      n_mismatch=len(mism), protein_items=len(prot_items), protein_conditions=sorted({str(it["constraints"]) for it, _ in prot_items}),
                      nutrition_rules_used=rules, condition_kept=all(r.split(":c=")[0] in ("isocaloric", "within_energy_target") for r in rules))   # R5: isocaloric:c=<PROMISS c>
    allowed = {"table", "started_at", "ended_at", "session_type", "performed_at", "exercise", "set_index", "weight_kg", "reps", "set_type", "rir",
               "rest_seconds", "eaten_at", "energy_kcal", "carbs_g", "protein_g", "fat_g", "nutrient_source", "consumed_at", "kind", "caffeine_mg",
               "sleep_start", "sleep_end", "total_sleep_min", "method", "measured_at", "skeletal_muscle_kg", "body_fat_kg", "measurement_method"}
    for w in ("A", "B"):
        rows = ev["worlds"][w]["rows"]
        keys = set().union(*(r.keys() for r in rows))
        ts = [r.get("started_at") or r.get("eaten_at") or r.get("consumed_at") or r.get("sleep_start") or r.get("measured_at") for r in rows if r["table"] != "WorkoutSet"]
        rep[w].update(record_fields_outside_fitgraph=sorted(keys - allowed),
                      sets_after_session_start=all(s["performed_at"] >= max(x["started_at"] for x in rows if x["table"] == "WorkoutSession" and x["started_at"] <= s["performed_at"])
                                                   for s in rows if s["table"] == "WorkoutSet"), n_rows=len(rows), timestamps_parsed=len(ts))
    rep["pass"] = all(rep[w]["n_mismatch"] == 0 and rep[w]["condition_kept"] and not rep[w]["record_fields_outside_fitgraph"] for w in ("A", "B"))
    json.dump(rep, open(os.path.join(OUT, "reconcile.json"), "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str)[:4000])
    return rep


def validate() -> dict:
    import fitgraph_adapter as fa
    url = fa._env_isolated()
    with gzip.open(EVENTS, "rt", encoding="utf-8") as f:
        ev = json.load(f)
    rep = dict(check="B5", fixture_label=ev["fixture_label"], form=ev.get("form", "r1"), model_label=ev.get("model_label"), db=fa._prepare_db(url))
    from collections import Counter
    from sqlalchemy import func, select
    from app.core.db import session_factory
    from app.models import BodyMeasurement, CaffeineIntake, Meal, SleepRecord, WorkoutSession, WorkoutSet
    from app.semantic import converter as cv
    from app.semantic.validation import validate_graph
    db = session_factory()()
    tax = cv.build_taxonomy_graph(db)
    models = dict(WorkoutSession=WorkoutSession, Meal=Meal, CaffeineIntake=CaffeineIntake, SleepRecord=SleepRecord, BodyMeasurement=BodyMeasurement)
    verdicts, readback = [], {}
    for w in ("A", "B"):
        rows = ev["worlds"][w]["rows"]
        generated = dict(Counter(r["table"] for r in rows))
        try:
            user, stats = fa.persist_rows(db, rows, f"fg-reset-p{ev['person']:03d}-{w.lower()}@research.invalid", custom_unmapped=True)
            db.commit()
        except Exception as e:                  # a DB constraint violation fails the check (reported, not hidden)
            db.rollback()
            rep[w] = dict(db_constraints_pass=False, db_error=f"{type(e).__name__}: {str(e)[:300]}", generated=generated)
            verdicts.append("FAIL")
            continue
        read_back = {t: int(db.scalar(select(func.count()).select_from(M).where(M.user_id == user.id))) for t, M in models.items()}
        read_back["WorkoutSet"] = int(db.scalar(select(func.count()).select_from(WorkoutSet).join(WorkoutSession)
                                                .where(WorkoutSession.user_id == user.id)))
        asserted, _ = cv.build_user_graphs(db, user)
        data = cv.new_graph()
        data += tax
        data += asserted
        sh = validate_graph(data)
        unsupported = stats["dropped_unmapped_exercise"] + sum((stats.get("unhandled_tables") or {}).values())
        recon = {t: dict(generated=generated.get(t, 0), written=stats["written"].get(t, 0), read_back=read_back.get(t, 0))
                 for t in sorted(set(generated) | set(read_back))}
        complete = all(v["generated"] == v["written"] == v["read_back"] for v in recon.values())
        v = "PASS" if complete and unsupported == 0 and sh["conforms"] else ("PARTIAL" if sh["conforms"] else "FAIL")
        verdicts.append(v)
        rb = _read_back(db, user, stats)
        readback[w] = rb
        rep[w] = dict(db_constraints_pass=True, reconciliation=recon, unsupported_rows=unsupported, failed_rows=0,
                      custom_exercises_created=stats["custom_exercises_created"], sets_by_exercise_source=stats["sets_by_exercise_source"],
                      shacl_conforms=sh["conforms"], shacl_violations=sh["violation_count"], shacl_results=sh["results"][:10], verdict=v)
    db.close()
    with gzip.open(os.path.join(OUT, "readback.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(readback, f, default=str)
    rep["verdict"] = "PASS" if all(v == "PASS" for v in verdicts) else ("FAIL" if "FAIL" in verdicts else "PARTIAL")
    rep["pass"] = rep["verdict"] == "PASS"
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "shacl.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "db"}, indent=1, default=str)[:4000])
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export(*(int(a) for a in sys.argv[2:]))
    elif cmd == "export_r2":
        export(*(int(a) for a in sys.argv[2:]), form="r2")
    elif cmd == "export_r4":
        export(*(int(a) for a in sys.argv[2:]), form="r4")
    elif cmd == "export_r5":
        export(*(int(a) for a in sys.argv[2:]), form="r5")
    elif cmd == "export_r5r":
        export(*(int(a) for a in sys.argv[2:]), form="r5r")
    elif cmd == "export_s1":
        export(*(int(a) for a in sys.argv[2:]), form="s1")
    elif cmd == "export_s2":
        export(*(int(a) for a in sys.argv[2:]), form="s2")
    elif cmd == "export_r6c":
        export(*(int(a) for a in sys.argv[2:]), form="r6c")
    elif cmd == "export_r6c4e":                # R6-C C4-RCT-A2 adopted law E
        export(*(int(a) for a in sys.argv[2:]), form="r6c4e")
    elif cmd == "validate":
        validate()
    elif cmd == "reconcile":
        reconcile()
    else:
        raise SystemExit(__doc__)
