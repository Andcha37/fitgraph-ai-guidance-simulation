"""M06 Physiological input Phi (R6-M).

Input:  the day's actual events (DayEvents: executed set rows, session minutes, intake energy and macros), the current
        state (latent strength for the load category of direct sets; body weight for protein per kg and session energy),
        the 7-day rolling windows (RollingExposure), the person (traits, base activity delta), symbols, pi0 parameters
Output: physiology input u = (EI, CI, E_ex in kJ/day; g[3] bench/squat/deadlift; gM; fP; delta) and its log entry,
        plus the 7-day quantities used by the weekly record (V7, wbar, rir_bar, P7, sessions)
Code:   the aggregation part of the former simulate_world, moved; dose_strength(_r2), dose_smm(_r2), f_rir, f_protein,
        w_load, session_met / session_energy_kj_age unchanged; `w_load_from_reps` moved from fg_reset_engine.
Guidance plans and decisions are not inputs. The set-by-set accumulation keeps the original order.
"""
from __future__ import annotations

import collections

import numpy as np

import behaviour_v2 as bv
import fg_reset_physio as fp
import observation_model as om
import p3_005_params as pp
from physiology_hall import KCAL

# ------------------------------------------------------------------ R1: per-set dose quantities (D1)
_NUZZO_MAIN_60 = om.reps_mean_sd(fp.LOAD_LIMITS[0], "squat")[0]     # main model (all exercises but bench / leg press)
_NUZZO_MAIN_80 = om.reps_mean_sd(fp.LOAD_LIMITS[1], "squat")[0]


def w_load_from_reps(reps: int, rir_target: int) -> float:
    """Load category of a set of an exercise without a 1RM in the model (indirect lifts): Nuzzo main model inverted at
    reps + RIR target (mean reps decrease with load: rho < 0.60 <=> reps + RIR > mean reps at 60 %)."""
    R = reps + rir_target
    return fp.W_LOAD_LOW if R > _NUZZO_MAIN_60 else (1.0 if R > _NUZZO_MAIN_80 else fp.W_LOAD_HIGH)


def day_sets(set_rows: list, x: np.ndarray, rir_target) -> tuple[dict, dict, int, int, float]:
    """Per-lift direct-equivalent sets V_day (direct 1, indirect 0.5), load-weighted VW_day, total sets, squat + deadlift
    sets, RIR sum of one day's executed set rows (original accumulation order)."""
    V_day = {l: 0.0 for l in fp.LIFTS}
    VW_day = {l: 0.0 for l in fp.LIFTS}                     # role x w_L (load category) per lift
    total_sets, sq_dl, rir_sum = 0, 0, 0.0
    for row in set_rows:
        ex, w, reps, rir = row["exercise"], row["weight_kg"], row["reps"], row["rir"]
        meta = bv.ALL_EXERCISES[ex]
        lift = meta["lift"]
        if reps > 0:
            total_sets += 1
            # proximity to failure: big-three direct sets from load, reps and A (= the recorded RIR);
            # other exercises have no latent capacity -> the policy's RIR target
            rir_sum += rir if (meta["role"] == "direct" and rir is not None) else rir_target
            if lift:
                role = 1.0 if meta["role"] == "direct" else 0.5
                V_day[lift] += role
                if meta["role"] == "direct" and w is not None:
                    wl = fp.w_load(w / float(x[fp.I_S][fp.LIFTS.index(lift)]))     # load / latent 1RM
                else:
                    wl = w_load_from_reps(int(reps), rir_target)
                VW_day[lift] += role * wl
            if ex in ("barbell_back_squat", "barbell_deadlift"):
                sq_dl += 1
    return V_day, VW_day, total_sets, sq_dl, rir_sum


class RollingExposure:
    """The 7-day windows of executed sets and protein per kg (state of M06)."""

    def __init__(self):
        self.sets_window = collections.deque(maxlen=7)
        self.prot7 = collections.deque(maxlen=7)                 # actual daily protein g / kg (7-day mean -> f_P)

    def day_input(self, ev, x: np.ndarray, W_now: float, P: dict, sym: fp.Symbols, bp, age: float) -> tuple[dict, dict, dict]:
        V_day, VW_day, total_sets, sq_dl, rir_sum = day_sets(ev.set_rows, x, bp.rir_target)
        minutes = ev.minutes
        self.sets_window.append(dict(V_day, total=total_sets, rir_sum=rir_sum, **{f"W_{l}": VW_day[l] for l in fp.LIFTS}))
        self.prot7.append(ev.prot / 4.0 / W_now)
        sets_window = self.sets_window
        V7 = np.array([sum(d[l] for d in sets_window) for l in fp.LIFTS])
        VW7 = np.array([sum(d[f"W_{l}"] for d in sets_window) for l in fp.LIFTS])
        wbar = np.where(V7 > 0, VW7 / np.where(V7 > 0, V7, 1.0), 0.0)
        r2 = sym.form == "r2"
        g = wbar * (fp.dose_strength_r2(V7) if r2 else fp.dose_strength(V7, sym.V_ref))   # V = 0 -> g = 0 (wbar unused)
        if getattr(sym, "c4_law", None) is not None and getattr(sym, "c4_variant", None) == "E":
            # A2 stimulus G1: g = w_L F f_s(V/F), F = days in the 7-day window with sets of the lift (direct or indirect)
            F7 = np.array([sum(1 for d in sets_window if d[l] > 0) for l in fp.LIFTS], float)
            Fs = np.where(F7 > 0, F7, 1.0)
            g = np.where(V7 > 0, wbar * F7 * fp.dose_strength_r2(V7 / Fs), 0.0)
        n7 = sum(d["total"] for d in sets_window)
        rir_bar = sum(d["rir_sum"] for d in sets_window) / n7 if n7 > 0 else None
        P7 = float(np.mean(self.prot7))
        gM, fP = 0.0, 1.0
        if n7 > 0:
            gM = (fp.dose_smm_r2(n7 / bv.N_MUSCLE_GROUPS, rir_bar) if r2
                  else fp.dose_smm(n7 / bv.N_MUSCLE_GROUPS, sym.V_B) * fp.f_rir(rir_bar, sym.RIR_B))
            fP = fp.f_protein(P7, sym.alpha_P, sym.P_B)
        E_ex = 0.0
        if minutes > 0:
            met, code = pp.session_met(sq_dl, total_sets, False)
            E_ex = pp.session_energy_kj_age(code, met, W_now, minutes, age, bp.met_replaced, True)
        u = dict(EI=ev.EI_kcal * KCAL, CI=ev.carb * KCAL, E_ex=E_ex, g=g, gM=gM, fP=fP, delta=P["delta_base"])
        log = dict(EI=u["EI"], CI=u["CI"], E_ex=E_ex, g=[float(v) for v in g], gM=gM, fP=fP, nut_rule=ev.nut_rule, q=ev.q, A=ev.A,
                   E_macro_kcal=ev.Em, P_g=ev.prot / 4.0, C_g=ev.carb / 4.0, F_g=ev.fat / 9.0)
        week = dict(V7=V7, wbar=wbar, rir_bar=rir_bar, P7=P7, gM=gM, fP=fP, E_ex=E_ex,
                    sessions=sum(1 for d in sets_window if d["total"] > 0))
        return u, log, week
