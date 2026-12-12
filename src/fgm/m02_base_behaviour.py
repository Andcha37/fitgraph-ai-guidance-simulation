"""M02 Base behaviour pi0 (R6-M).

Input:  person traits (behaviour_v2.PersonTraits, with this week's planned frequency), week, CRN, pi0 parameters
Output: base weekly plan (behaviour_v2.WeekPlan)
Code:   behaviour_v2.make_traits / base_plan (unchanged); `_bp_v2` moved from fg_reset_engine (re-exported there).
No access to latent state, other worlds or Guidance.
"""
from __future__ import annotations

import behaviour_v2 as bv


def _bp_v2(pi0: dict | None = None) -> bv.BehaviourParamsV2:
    """Existing pi_0 machinery with the reference-path switches: complete logging, no decay, no penalties.
    pi0 (R2): estimated exercise selection, RIR target and the removed caffeine day-to-day SD."""
    return bv.BehaviourParamsV2(decay=False, sleep_short_penalty=0.0, log_prob=1.0, caffeine_sleep_mode="legacy",
                                late_caffeine_sleep_h_per_100mg=0.0, inappropriate_share=0.0, **(pi0 or {}))


def base_plan(tr_w: bv.PersonTraits, week: int, crn: bv.CRN, bp: bv.BehaviourParamsV2) -> bv.WeekPlan:
    return bv.base_plan(tr_w, week, crn, bp)
