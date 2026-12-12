"""FG-RESET-001 S3: KNHANES-based virtual population for the S2 engine (docs/fg_reset_001_s3_prereg.md S3-2).

Same generator call as integration_003_3 (real-data parameters from results/, which is git-ignored). Generated rows are
LOCAL ONLY: this module returns them to the caller and never prints or writes them.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_population_v2 as g2  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FILES = dict(params=os.path.join(RES, "knhanes_model_params.json"),
             strength=os.path.join(RES, "v003_1", "strength_params_v2.json"),
             caffeine=os.path.join(RES, "v003_2", "caffeine_validation_v2b.json"),
             nutrition=os.path.join(RES, "v003_3", "nutrition_joint.json"),
             smm_conditional=os.path.join(RES, "v003_3", "smm_conditional_model.json"))


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def available() -> dict:
    return {k: os.path.exists(p) for k, p in FILES.items()}


def knhanes_population(n: int, seed: int):
    """Returns (population DataFrame, nutrition params) from the local real-data parameters (N1 / emp, DOMESTIC_BREWED)."""
    miss = [k for k, ok in available().items() if not ok]
    if miss:
        raise FileNotFoundError(f"local KNHANES-derived parameter files missing: {miss}")
    params = _load(FILES["params"])
    sp = _load(FILES["strength"])
    cp = _load(FILES["caffeine"])["scenarios"]["DOMESTIC_BREWED"]["params"]
    nut = _load(FILES["nutrition"])["params"]
    cm = _load(FILES["smm_conditional"])
    old = dict(g2.DEFAULT_SCENARIO)
    g2.DEFAULT_SCENARIO.update(nutrition_model="N1", nutrition_resid="emp")
    try:
        pop, _ = g2.generate_population_v2(params, sp, cp, None, n, seed, {"caffeine_scenario": "DOMESTIC_BREWED"},
                                           nutrition_params=nut, smm_conditional=cm)
    finally:
        g2.DEFAULT_SCENARIO.clear()
        g2.DEFAULT_SCENARIO.update(old)
    pop["population_source"] = "knhanes_params_local"
    return pop, nut
