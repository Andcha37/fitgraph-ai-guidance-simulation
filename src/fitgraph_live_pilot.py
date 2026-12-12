"""FG-P5-001b live integration test: one artificial person, 4 weeks, real FitGraph Analytics and AI Guidance.

Approved by the researcher on 2026-12-07: paid test call, budget cap USD 1.00, one artificial human generated
independently of KNHANES (and of any parameter estimated from it); no 52-week run, no large-scale paid calls.

Run with the FitGraph backend interpreter (the FitGraph project DB cluster on port 5433 must be running):
    <backend>/.venv/Scripts/python.exe src/fitgraph_live_pilot.py mock     # dry run, mock provider, zero cost
    <backend>/.venv/Scripts/python.exe src/fitgraph_live_pilot.py live     # real provider, hard cap USD 1.00

Design
- Person: hand-specified round values (below), NOT drawn from the KNHANES-fitted generator. Strength growth uses the
  OpenPowerlifting fit (not KNHANES) with mapping 'fixed' (β = fixed effects at the person's covariates; a rank needs
  a population). Behaviour parameters: scenario 'mid' (L3).
- Clock: simulator day 0 = 2026-11-02 (Monday) so that every record is in the past relative to the service clock.
- Each Monday, every world persists its newly *recorded* events (before 00:00) into its own FitGraph user in the
  isolated DB `fitgraph_research_sim` and calls the real Analytics (build_training_evidence, build_bundle).
  World B additionally calls the real agent (run_agent, guidance=True) from week 0 (onboarding) to week 3.
- The provider is wrapped in BudgetLLM: before every call the worst case (estimated input + max output tokens) must
  fit under the remaining cap, otherwise the call is not made (the run ends with error 'research_budget_cap').
- Guidance items -> guidance_parser -> P_D / P_J / K (behaviour_v2) -> executed events -> physiology (system_v3).
Output: results/p5_001b_live/<mode>/report.json (local).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
CAP_USD = 1.00
MIN_START_USD = 0.20          # a Guidance run is started only if at least this much budget is left
SEED = 20261208
DAYS = 28
T0 = datetime(2026, 11, 2)    # Monday

# ---------------------------------------------------------------- the artificial person (invented; not KNHANES)
PERSON = dict(pid="live-art-001", sex=1, age=31.0, HE_ht=177.0, HE_wt=80.0, FM=16.0, SMM_kg=35.0,
              latent_e1rm_bench_kg=85.0, latent_e1rm_squat_kg=110.0, latent_e1rm_deadlift_kg=135.0,
              rt_days_label="3", SLP_WEEK=6.3, caf_day_total_mg=300.0,
              caf_day_events=json.dumps([{"hour": 9.0}, {"hour": 15.5}]))
PERSON_NOTE = ("hand-specified round values (male, 31 y, 177 cm, 80 kg, 20 % fat, SMM 35 kg, e1RM 85/110/135 kg, "
               "3 sessions/week, 6.3 h sleep, 300 mg caffeine at 09:00 and 15:30); no KNHANES row, aggregate or fitted "
               "parameter is used")


def _h(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]


class BudgetLLM:
    """Wraps the service's provider; refuses a call whose worst case would exceed the remaining cap."""

    def __init__(self, inner, cap_usd: float):
        from app.agent.cost import PRICES, PRICED_AS

        self.inner, self.cap = inner, cap_usd
        self.name, self.model = inner.name, inner.model
        p = PRICES.get(inner.model) or PRICES[PRICED_AS]
        self.p_in, self.p_out = p["long_context"]["input"] / 1e6, p["long_context"]["output"] / 1e6   # conservative
        self.max_out = getattr(inner, "_max", 25000)
        self.spent, self.calls, self.refused = 0.0, [], 0

    def respond(self, **kw):
        from app.agent.cost import Usage, estimate_usd
        from app.agent.providers import LLMTurn

        chars = sum(len(json.dumps(kw.get(k), ensure_ascii=False, default=str)) for k in ("instructions", "input_items", "tools"))
        worst = (chars / 2.0) * self.p_in + self.max_out * self.p_out
        if self.spent + worst > self.cap:
            self.refused += 1
            return LLMTurn(None, [], Usage(), 0.0, error="research_budget_cap")
        turn = self.inner.respond(**kw)
        c = estimate_usd(self.model, turn.usage)
        self.spent += c
        self.calls.append(dict(**turn.usage.dict(), cost_usd=c, worst_case_usd=round(worst, 4), error=turn.error,
                               latency_ms=round(turn.latency_ms)))
        return turn


def main(mode: str):
    import fitgraph_adapter as fa

    url = fa._env_isolated(force_mock=(mode in ("mock", "replay")))
    if mode == "live":
        os.environ["FITGRAPH_AGENT_PROVIDER"] = "openai"
    from app.core.config import get_settings
    get_settings.cache_clear()
    db_info = fa._prepare_db(url)
    import behaviour_v2 as bv
    import guidance_parser as gp
    import pilot_engine as pe
    import system_v3 as s3
    from app.agent.providers import get_agent_llm
    from app.agent.runner import run_agent
    from app.analytics.evidence_snapshot import build_training_evidence
    from app.core.db import session_factory
    from app.guidance import service as gsvc
    from app.models import Recommendation
    from app.models.guidance import TrainingProfile
    from app.scenarios.bundle import build_bundle

    bv.T0 = T0
    pe.bv.T0 = T0
    out_dir = os.path.join(ROOT, "results", "p5_001b_live", mode) if mode != "replay" else os.path.join(ROOT, "results", "p5_003", "replay_smoke")
    stored = {g["week"]: g.get("items") or [] for g in json.load(open(os.path.join(ROOT, "results", "p5_001b_live", "live", "report.json"),
                                                                       encoding="utf-8"))["guidance"]} if mode == "replay" else {}
    os.makedirs(out_dir, exist_ok=True)
    db = session_factory()()
    llm = BudgetLLM(get_agent_llm(), CAP_USD)
    if mode == "live" and llm.name != "openai":
        raise SystemExit("live mode but the provider is not the real one")
    opl = json.load(open(pe.OPL))["fits"]
    lat = json.load(open(pe.LAT))
    cfg, bp = pe.PhysioConfig(tau_M=26.0, mapping="fixed"), bv.params_for("mid", load_progression="rir" if mode != "replay" else "acsm_rir")
    if mode == "replay":
        cfg.pal_total = 1.54        # hand-specified like the rest of the invented person (Han 2023 mean, men 20-39 y)
    person = dict(PERSON)
    if mode == "replay":
        # FG-P3-005 (F2) needs a usual N1 composition; the invented person gets the median of the synthetic demo fixture
        # (demo_params, not KNHANES)
        demo = pe.demo_population(200, SEED)
        for c in ("N_usual_share_C", "N_usual_share_P", "N_usual_share_F", "N_w_sd_logE", "N_w_sd_alrC", "N_w_sd_alrP"):
            person[c] = float(demo[c].median())
        sh = sum(person[f"N_usual_share_{k}"] for k in "CPF")
        for k in "CPF":
            person[f"N_usual_share_{k}"] /= sh
    P, info = pe.setup_person(person, 0, cfg, bp, SEED, {}, opl, lat)
    if P is None:
        raise SystemExit(f"setup failed: {info}")
    tr = P["traits"]
    users, persisted, analytics, guidance = {}, {"A": set(), "B": set()}, [], []
    for w in ("A", "B"):
        u = fa.create_user(db, f"live-art-001-{w.lower()}{'-replay' if mode == 'replay' else ''}@research.invalid")
        db.add(TrainingProfile(user_id=u.id, goal="strength", experience_years=None, sessions_per_week=tr.n0, session_minutes=60,
                               equipment=["barbell", "dumbbell", "machine", "cable"], excluded_exercise_ids=[],
                               notes="artificial research person"))
        db.commit()
        users[w] = u

    def analytics_fn(world, store, now, week):
        u = users[world]
        new = []
        for t in store.rows:
            for r in store.query(t, now):
                if id(r) not in persisted[world]:
                    persisted[world].add(id(r))
                    new.append(dict(table=t, **r))
        st = fa.add_rows(db, u, new) if new else dict(rows_in=0)
        db.refresh(u)
        today = now.date()
        ev = build_training_evidence(db, u, today=today)
        bd = build_bundle(db, u, today=today)
        rec = dict(world=world, week=week, today=today.isoformat(), rows_added=st, evidence_hash=_h(fa._strip(ev)),
                   bundle_hash=_h(fa._strip(bd)), data_version=u.data_version)
        analytics.append(rec)
        return dict(evidence=ev, hash=rec["evidence_hash"])

    def guidance_fn(I_real, store, now, week, plan_self):
        g = dict(week=week, today=now.date().isoformat(), called=False)
        guidance.append(g)
        if mode == "replay":
            # FG-P5-003 zero-cost smoke: the stored live items of this week are replayed (no agent call, no provider call)
            items = list(stored.get(week, []))
            g.update(replayed=True, items=items)
            ref = gp.observed_reference(store, now)
            parsed, log = gp.parse_items(items, plan_self, ref, week)
            g.update(parsed=parsed, parse_log=log, plan_self=dict(train_days=plan_self.train_days, sets=plan_self.sets),
                     reference={k: v for k, v in ref.items() if k != "last_set"}, last_set=ref["last_set"])
            return parsed
        if llm.cap - llm.spent < MIN_START_USD:
            g["skipped"] = f"remaining budget {llm.cap - llm.spent:.3f} < {MIN_START_USD}"
            return []
        n0 = len(llm.calls)
        t = time.perf_counter()
        out = run_agent(db, users["B"], gsvc.DEFAULT_REQUEST, today=now.date(), llm=llm, guidance=True)
        g.update(called=True, seconds=round(time.perf_counter() - t, 1), agent_status=out.get("status"),
                 guidance_status=(out.get("guidance") or {}).get("status"), errors=(out.get("guidance") or {}).get("errors"),
                 usage=(out.get("usage") or {}).get("totals"), cost_usd_service_estimate=(out.get("usage") or {}).get("estimated_cost_usd"),
                 llm_calls=llm.calls[n0:], answer_excerpt=((out.get("answer") or {}).get("text") or "")[:1500])
        rid = (out.get("guidance") or {}).get("recommendation_id")
        items = []
        if rid:
            rec = db.get(Recommendation, rid)
            items = list(rec.items or [])
            gsvc.record_event(db, rec, "viewed", None)
            g["recommendation_id"] = rid
            g["explanation"] = rec.explanation
        g["items"] = items
        ref = gp.observed_reference(store, now)
        parsed, log = gp.parse_items(items, plan_self, ref, week)
        g.update(parsed=parsed, parse_log=log, plan_self=dict(train_days=plan_self.train_days, sets=plan_self.sets),
                 reference={k: v for k, v in ref.items() if k != "last_set"}, last_set=ref["last_set"])
        return parsed

    res = {}
    for w in ("A", "B"):
        res[w] = pe.simulate_world(P, 0, w, bp, cfg, SEED, days=DAYS, keep_events=True, analytics_fn=analytics_fn,
                                   guidance_fn=guidance_fn, guidance_week0=True)
    # record the person's decisions in FitGraph (accepted / modified / rejected / noted); no response = no event
    dmap = {"accept": "accepted", "modify": "modified", "reject": "rejected", "later": "noted"}
    by_week = {g["week"]: g for g in guidance}
    for d in res["B"]["decisions"]:
        g = by_week.get(d["week"])
        src = next((p["source_item_id"] for p in g.get("parsed", []) if p["item_id"] == d["item_id"]), None) if g else None
        if g and g.get("recommendation_id") and src and d["D"] in dmap:
            gsvc.record_event(db, db.get(Recommendation, g["recommendation_id"]), dmap[d["D"]], src,
                              detail=dict(target_var=d["target_var"], J=d["J"], source="simulated_person"))
    # report
    def week_events(r):
        ev = [e for e in r["event_rows"] if e["table"] == "WorkoutSet" and e["recorded"]]
        wk = {}
        for e in ev:
            k = (datetime.fromisoformat(e["performed_at"]) - T0).days // 7
            x = wk.setdefault(k, {})
            s = x.setdefault(e["exercise"], dict(sets=0, loads=set(), reps=[], rest=set()))
            s["sets"] += 1
            s["loads"].add(e["weight_kg"])
            s["reps"].append(e["reps"])
            s["rest"].add(e["rest_seconds"])
        return {k: {ex: dict(sets=v["sets"], loads=sorted(v["loads"]), reps_mean=round(sum(v["reps"]) / len(v["reps"]), 2),
                             rest=sorted(v["rest"])) for ex, v in x.items()} for k, x in sorted(wk.items())}

    def daily(r, kind):
        rows = [e for e in r["event_rows"] if e["table"] == kind]
        return rows

    lat0 = s3.outcomes_latent(P["model"], P["x0"])
    rep = dict(stage="FG-P5-001b live", mode=mode, approved="researcher, 2026-12-07: paid test, cap USD 1.00, 1 non-KNHANES person, 4 weeks",
               person=PERSON, person_note=PERSON_NOTE, person_setup={k: info.get(k) for k in ("beta_bench", "beta_squat", "beta_deadlift", "c_bench", "c_squat",
                                                                                              "c_deadlift", "M0", "L0", "EI_b", "n0", "lifts_done")},
               traits=dict(lifts_done=tr.lifts_done, sets_per_ex=tr.sets_per_ex, accessories=tr.accessories, sleep_mean_h=tr.sleep_mean_h,
                           bedtime_h=tr.bedtime_h, p_exec=tr.p_exec, meal_n=tr.meal_n),
               db=db_info, provider=llm.name, model=llm.model, cap_usd=CAP_USD, spent_usd=round(llm.spent, 6), refused_calls=llm.refused,
               llm_calls=llm.calls, analytics=analytics, guidance=guidance, decisions_B=res["B"]["decisions"],
               weekly={w: res[w]["weekly"] for w in res}, workouts={w: week_events(res[w]) for w in res},
               events_count={w: {f"{k[0]}|{k[1]}": v for k, v in res[w]["events"].items()} for w in res}, traj_hash={w: res[w]["traj_hash"] for w in res},
               latent_day0=lat0, latent_final={w: s3.outcomes_latent(P["model"], res[w]["x_final"]) for w in res},
               diag={w: res[w]["diag"] for w in res}, guard={w: res[w]["guard"] for w in res},
               leak_max_seconds={w: res[w]["leak_max_seconds"] for w in res})
    rep["tau_day28"] = {k: rep["latent_final"]["B"][k] - rep["latent_final"]["A"][k] for k in rep["latent_final"]["A"]}
    rep["analytics_identical_week0"] = (len({a["evidence_hash"] for a in analytics if a["week"] == 0}) == 1)
    json.dump(rep, open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
    db.close()
    print(json.dumps(dict(mode=mode, spent_usd=rep["spent_usd"], refused=llm.refused, n_llm_calls=len(llm.calls),
                          guidance=[dict(week=g["week"], called=g["called"], status=g.get("guidance_status"), agent=g.get("agent_status"),
                                         n_items=len(g.get("items", [])), n_parsed=len(g.get("parsed", [])), skipped=g.get("skipped"))
                                    for g in guidance],
                          decisions=[(d["week"], d["target_var"], d["D"], round(d["J"], 2)) for d in res["B"]["decisions"]],
                          tau_day28={k: round(v, 4) for k, v in rep["tau_day28"].items()},
                          analytics_identical_week0=rep["analytics_identical_week0"], traj_hash=rep["traj_hash"]), indent=1, ensure_ascii=False))
    return rep


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m not in ("mock", "live", "replay"):
        raise SystemExit(__doc__)
    main(m)
