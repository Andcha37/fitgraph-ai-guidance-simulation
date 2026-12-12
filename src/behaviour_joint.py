"""Behaviour-conditional joint probability model (FG-P4-001), daily events in time order.

Layers (design §22.4; behavior_intervention_evidence.md):
  u_base   daily sleep, caffeine, exercise, meals from person traits, weekday, AR(1) day states   (both worlds)
  u_self   Analytics response: shift of the exercise logit when the Analytics insight (computed only from
           records up to day t-1) shows the person below plan; habituates                     (both worlds)
  D        Guidance response category (accept / later / other / none), B only
  u_actual execution given D; physical feasibility is applied downstream by the rep-capacity model
Order within day t:  sleep (night ending on day t) -> caffeine -> exercise decision -> meal count.

Variance structure per behaviour k: x_ikt = mu_k + a_ik + e_ikt,  a_ik ~ N(0, sd_between_k^2) (between persons),
e_ikt = phi_k e_ik,t-1 + sqrt(1 - phi_k^2) * sd_within_k * eps  (stationary within-person AR(1)).

Random numbers: per person, one SeedSequence spawns independent streams per layer ('traits', 'base',
'analytics', 'guidance', 'execution'). Every day consumes a fixed number of draws from each stream whatever
happens, so the base and analytics streams are identical in A and B (common random numbers), and a decision
on day t uses only draws dated <= t.

EVERY numeric parameter below is an L3 scenario value (no FitGraph pilot data). The Oba et al. 2025 response
shares are a reference scenario from an external study (EMI for physical activity, Japan, n = 20 EMI arm,
3 prompts/day x 21 days), not FitGraph parameters; their 4th category is computed as the remainder and is
mostly unanswered prompts (EMA compliance 79.5 %), not rejection.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

N_DRAW = dict(base=6, analytics=1, guidance=2, execution=2)   # draws per day per stream (fixed)
RESPONSES = ("accept", "later", "other", "none")
OBA_2025 = dict(accept=0.275, later=0.448, other=0.102)       # JMIR Form Res 2025;9:e79360, Results (read)


@dataclass(frozen=True)
class BehaviourParams:
    # sleep (h)
    sleep_mu: float = 7.0
    sleep_sd_between: float = 0.6
    sleep_sd_within: float = 0.9
    sleep_phi: float = 0.3
    sleep_weekend: float = 0.5
    # caffeine servings ~ Poisson(exp(eta))
    caf_log_mu: float = np.log(1.5)
    caf_sd_between: float = 0.6
    caf_short_sleep: float = 0.08      # per hour below 7 h
    # exercise logit
    ex_logit_mu: float = -0.4
    ex_sd_between: float = 1.0
    ex_sd_within: float = 0.8
    ex_phi: float = 0.2
    ex_planned: float = 1.5            # planned training day
    ex_sleep: float = 0.15             # per hour of sleep above 7 h
    ex_consecutive: float = -0.5       # trained yesterday
    # meals: count 1..5 with probabilities shifted by a person effect
    meal_probs: tuple = (0.03, 0.22, 0.55, 0.15, 0.05)
    # Analytics response (both worlds)
    psi_A: float = 0.3                 # logit shift when below plan
    psi_A_hab: float = 0.02            # habituation per exposure (structural, HeartSteps-like ~2%/day)
    # Guidance (B only)
    p_resp: tuple = (OBA_2025["accept"], OBA_2025["later"], OBA_2025["other"])
    resp_hab: float = 0.0              # per-exposure decay of accept share (moves mass to 'none'); 0 in reference
    p_exec_accept: float = 0.52        # intention-behaviour gap ~48 %
    p_exec_later: float = 0.25


def response_probs(p: BehaviourParams, n_prior: int) -> np.ndarray:
    a, l, o = p.p_resp
    a_t = a * (1.0 - p.resp_hab) ** n_prior
    probs = np.array([a_t, l, o, 0.0])
    probs[3] = 1.0 - probs[:3].sum()
    if probs.min() < 0 or abs(probs.sum() - 1.0) > 1e-12:
        raise ValueError(f"response distribution not normalised: {probs}")
    return probs


def meal_probs(p: BehaviourParams, shift: float) -> np.ndarray:
    base = np.log(np.asarray(p.meal_probs, float))
    k = np.arange(1, len(base) + 1) - 3.0
    w = np.exp(base + shift * k)
    return w / w.sum()


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _norm_ppf(u):
    from scipy.stats import norm
    return norm.ppf(u)


@dataclass
class PersonStreams:
    traits: np.ndarray
    U: dict          # layer -> (days, N_DRAW[layer]) uniforms

    @classmethod
    def make(cls, seed, person: int, days: int) -> "PersonStreams":
        ss = np.random.SeedSequence([int(seed), int(person)])
        kids = dict(zip(("traits", "base", "analytics", "guidance", "execution"), ss.spawn(5)))
        traits = np.random.default_rng(kids["traits"]).standard_normal(4)
        U = {k: np.random.default_rng(kids[k]).random((days, n)) for k, n in N_DRAW.items()}
        return cls(traits=traits, U=U)


def simulate_person(streams: PersonStreams, days: int, plan: np.ndarray, p: BehaviourParams = BehaviourParams(),
                    world: str = "A", guidance_on: bool = True, start_weekday: int = 0) -> dict:
    """plan: (days,) 0/1 planned training days. Returns the daily event table (lists)."""
    a_sleep, a_caf, a_ex, a_meal = streams.traits * np.array([p.sleep_sd_between, p.caf_sd_between, p.ex_sd_between, 0.3])
    rec = {k: [] for k in ("sleep_h", "caffeine", "trained", "meals", "u_base_logit", "analytics_shift",
                           "below_plan", "rec_issued", "response", "executed_by_guidance", "sleep_out_of_range")}
    e_sleep = e_ex = 0.0
    n_A = n_G = 0
    for t in range(days):
        ub, ua, ug, ue = (streams.U[k][t] for k in ("base", "analytics", "guidance", "execution"))
        wd = (start_weekday + t) % 7
        # sleep
        e_sleep = p.sleep_phi * e_sleep + np.sqrt(1 - p.sleep_phi ** 2) * p.sleep_sd_within * _norm_ppf(ub[0])
        sleep = p.sleep_mu + a_sleep + (p.sleep_weekend if wd >= 5 else 0.0) + e_sleep
        # caffeine (Poisson by inversion of a uniform)
        lam = np.exp(p.caf_log_mu + a_caf + p.caf_short_sleep * max(0.0, 7.0 - sleep))
        caf, cdf, pk, k = 0, 0.0, np.exp(-lam), 0
        cdf = pk
        while ub[1] > cdf and k < 50:
            k += 1
            pk *= lam / k
            cdf += pk
        caf = k
        # Analytics insight from records up to t-1 only
        last7 = rec["trained"][max(0, t - 7):t]
        plan7 = plan[max(0, t - 7):t]
        below = t >= 7 and sum(last7) < plan7.sum()
        shift_A = p.psi_A * (1 - p.psi_A_hab) ** n_A if below else 0.0
        if below:
            n_A += 1
        # exercise
        e_ex = p.ex_phi * e_ex + np.sqrt(1 - p.ex_phi ** 2) * p.ex_sd_within * _norm_ppf(ub[2])
        trained_yday = rec["trained"][-1] if t else 0
        logit = (p.ex_logit_mu + a_ex + p.ex_planned * plan[t] + p.ex_sleep * (sleep - 7.0)
                 + p.ex_consecutive * trained_yday + e_ex)
        u_self = int(ub[3] < _sigmoid(logit + shift_A))
        # Guidance (B only): one recommendation on planned days
        issued = world == "B" and guidance_on and plan[t] == 1
        resp, by_G = None, 0
        if issued:
            probs = response_probs(p, n_G)
            resp = RESPONSES[int(np.searchsorted(np.cumsum(probs), ug[0], side="right"))]
            n_G += 1
            if not u_self:
                if resp == "accept" and ue[0] < p.p_exec_accept:
                    by_G = 1
                elif resp == "later" and ue[1] < p.p_exec_later:
                    by_G = 1
        trained = max(u_self, by_G)
        # meals
        mp = meal_probs(p, a_meal)
        meals = int(np.searchsorted(np.cumsum(mp), ub[4], side="right")) + 1
        for k_, v in (("sleep_h", sleep), ("caffeine", caf), ("trained", trained), ("meals", meals),
                      ("u_base_logit", logit), ("analytics_shift", shift_A), ("below_plan", int(below)),
                      ("rec_issued", int(issued)), ("response", resp), ("executed_by_guidance", by_G),
                      ("sleep_out_of_range", int(not 3.0 <= sleep <= 14.0))):
            rec[k_].append(v)
    return rec


def weekly_plan(days: int, sessions_per_week: int, start_weekday: int = 0) -> np.ndarray:
    pattern = {2: (0, 3), 3: (0, 2, 4), 4: (0, 1, 3, 4), 5: (0, 1, 2, 3, 4)}[sessions_per_week]
    return np.array([1 if (start_weekday + t) % 7 in pattern else 0 for t in range(days)])
