"""FG-P3-006 (14.3 D4): schema for QUALITATIVE Guidance content (no numbers are invented).

Numeric targets stay with the deterministic parser (guidance_parser v2). A qualitative item is decomposed into constructs:
    domain     sleep | caffeine | protein | carbohydrate | meal | load | frequency | recovery | recording | safety
    construct  one of CONSTRUCTS below
    direction  increase | decrease | earlier | maintain | regularise | record | conditional
    target     the behaviour variable the construct talks about (simulator name where one exists)
    condition  free-text condition copied from the item ("if sleep is disturbed"), or None
    magnitude  ALWAYS None here (a number would have to come from the item; none of these constructs carries one)
    path       effect path(s) through which a change of the target could act (E1-E9) or 'none'
    evaluable  'numeric' (parser) | 'categorical_scenario' (a path exists, the size is not stated) |
               'base_policy' (already the simulator's default behaviour) | 'recording' | 'not_evaluable' (no state/path)
The gold labels of the 21 stored live items (calibration/p3_006_qualitative_gold.json) were assigned by hand from the
item text (kept locally in results/p5_001b_live); the parser's coverage reason is compared with the gold category.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = os.path.join(ROOT, "calibration", "p3_006_qualitative_gold.json")

CONSTRUCTS = {
    "sleep_opportunity_increase": dict(domain="sleep", target="sleep_shift_min", path="E1,E2,E3,E4 (via sleep duration)", evaluable="categorical_scenario"),
    "bedtime_consistency": dict(domain="sleep", target="sleep variability", path="none (no regularity term; only nights <= 6 h act via E1)", evaluable="not_evaluable"),
    "caffeine_late_reduce_or_advance": dict(domain="caffeine", target="caffeine_latest_h / caffeine_rel", path="Gardiner f_C -> sleep -> E1-E4; E5 (less pre-session caffeine)", evaluable="categorical_scenario"),
    "caffeine_no_preworkout_add": dict(domain="caffeine", target="caffeine before session", path="E5 (keeps habitual: q_caf = 0)", evaluable="base_policy"),
    "caffeine_amount_time_check": dict(domain="caffeine", target="caffeine record", path="none (observation only)", evaluable="recording"),
    "protein_each_meal": dict(domain="protein", target="protein_g_per_kg", path="E6 (size not stated)", evaluable="categorical_scenario"),
    "carbohydrate_each_meal": dict(domain="carbohydrate", target="CI share", path="Hall glycogen/ECF only", evaluable="categorical_scenario"),
    "regular_meals": dict(domain="meal", target="meal timing", path="none (no meal-timing term)", evaluable="not_evaluable"),
    "rir_recording": dict(domain="recording", target="rir", path="observation -> load rule (already recorded when observed)", evaluable="recording"),
    "conditional_load_progression": dict(domain="load", target="load_rel", path="E7 via load (the ACSM/RIR rule is the base policy)", evaluable="base_policy"),
    "conditional_deload_if_fatigue": dict(domain="load", target="load_rel / sets", path="none (no fatigue state)", evaluable="not_evaluable"),
    "rest_day_if_soreness": dict(domain="recovery", target="train_days", path="none (no soreness state)", evaluable="not_evaluable"),
    "spread_sessions": dict(domain="frequency", target="train_days spacing", path="none (no spacing term)", evaluable="not_evaluable"),
    "adjust_workout_on_short_sleep": dict(domain="recovery", target="P(exec) / sets after short sleep", path="E2 (UNIDENTIFIED)", evaluable="categorical_scenario"),
    "no_forcing_frequency": dict(domain="frequency", target="planned days", path="none (keeps the plan)", evaluable="base_policy"),
    "record_completeness": dict(domain="recording", target="nutrition completeness flag", path="none", evaluable="recording"),
    "medical_referral": dict(domain="safety", target="-", path="none", evaluable="not_evaluable"),
}
GOLD_CATEGORIES = ("numeric_target", "keep", "recording", "qualitative")
PARSER_TO_GOLD = {"mapped": "numeric_target", "keep": "keep", "recording": "recording",
                  "unmapped_categorical": "qualitative", "unmapped_qualitative": "qualitative"}


def validate(label: dict) -> list[str]:
    errs = []
    if label.get("gold_category") not in GOLD_CATEGORIES:
        errs.append(f"bad gold_category {label.get('gold_category')}")
    for c in label.get("constructs", []):
        if c["construct"] not in CONSTRUCTS:
            errs.append(f"unknown construct {c['construct']}")
        if c.get("magnitude") is not None:
            errs.append("qualitative construct with a magnitude")
        if c.get("direction") not in ("increase", "decrease", "earlier", "maintain", "regularise", "record", "conditional"):
            errs.append(f"bad direction {c.get('direction')}")
    return errs


def load_gold() -> dict:
    return json.load(open(GOLD, encoding="utf-8"))


def agreement(gold: dict, parser_log: list[dict]) -> dict:
    by = {(r["week"], r["source_item_id"]): r["reason"] for r in parser_log}
    rows = []
    for g in gold["items"]:
        pr = by.get((g["week"], g["item_id"]))
        rows.append(dict(week=g["week"], item_id=g["item_id"], parser=pr, parser_as_gold=PARSER_TO_GOLD.get(pr), gold=g["gold_category"],
                         agree=PARSER_TO_GOLD.get(pr) == g["gold_category"]))
    ev = {}
    for g in gold["items"]:
        for c in g.get("constructs", []):
            k = CONSTRUCTS[c["construct"]]["evaluable"]
            ev[k] = ev.get(k, 0) + 1
    return dict(n=len(rows), n_agree=sum(r["agree"] for r in rows), rows=rows, constructs_by_evaluable=ev)
