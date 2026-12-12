"""M03 Analytics response piA (R6-M).

Input:  the world's observed store (records before Monday 00:00), week, reference weight; base plan; traits; CRN;
        piA parameters from BehaviourR; the world's current planned frequency n_std
Output: Analytics evidence (I_mock, I), revised planned frequency, traits of the week, self plan (behaviour_v2.WeekPlan)
Code:   Analytics provider = mock (behaviour_v2.mock_analytics + insight_from_mock, 'mock_test_only');
        reaction = behaviour_v2.revise_standard / self_plan (unchanged). The provider and the reaction are separate functions.
World 0 has no reaction (base plan). A and B use the same functions on their own records.
"""
from __future__ import annotations

import dataclasses

import behaviour_v2 as bv

ANALYTICS_SOURCE = "mock_test_only"


def analytics_mock(store: bv.ObservedStore, now, week: int, bw_ref: float) -> tuple[dict | None, dict]:
    """Analytics provider (mock). Week 0 has no records -> no evidence."""
    I_mock = bv.mock_analytics(store, now, bw_ref) if week > 0 else None
    return I_mock, bv.insight_from_mock(I_mock)


def response_params(beh) -> bv.BehaviourParamsV2:
    return bv.BehaviourParamsV2(psi_A=beh.psi_A, pi_A_rule=beh.pi_A_rule, psi_A_sleep=beh.psi_A_sleep, pi_A_coast=beh.pi_A_coast,
                                theta_up=beh.theta_up, theta_down=beh.theta_down)


def revise(n_std: float, I: dict, crn: bv.CRN, week: int, bpA: bv.BehaviourParamsV2, world: str, beh) -> float:
    """S1-1: the planned frequency is revised (same function in A and B; not in 0)."""
    if world != "0" and beh.pi_A_rule == "revision":
        n_std = bv.revise_standard(n_std, I, crn, week, bpA)
    return n_std


def traits_of_week(tr: bv.PersonTraits, n_std: float) -> bv.PersonTraits:
    return tr if n_std == tr.n_plan_mean else dataclasses.replace(tr, n_plan_mean=n_std)


def self_plan(pb: bv.WeekPlan, I: dict, tr_w: bv.PersonTraits, week: int, crn: bv.CRN, bpA: bv.BehaviourParamsV2, world: str) -> bv.WeekPlan:
    return pb if world == "0" else bv.self_plan(pb, I, tr_w, week, crn, bpA)
