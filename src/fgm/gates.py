"""R6-M support layer: run gates. The common gate (physiology symbols, pi0 / piA) and the Guidance gate (Guidance kernel)
are separate, so missing Guidance parameters never block worlds 0 and A (R6-M M3). `run_gate` is the unchanged union."""
from __future__ import annotations

import fg_reset_physio as fp
from fgm.contracts import R2_LABEL

GUIDANCE_KEYS = ("p_accept", "p_modify", "J_accept", "J_modify")


def _is_guidance(name: str) -> bool:
    return name in GUIDANCE_KEYS or name.startswith("J_eff:")


def _report(sym, beh, miss, label, reportable) -> dict:
    r2 = sym.form == "r2" and beh.J_eff_domain is not None
    return dict(missing=miss, fixture_label=label, results_reportable=reportable,
                model_label=((beh.model_label or R2_LABEL) if r2 and label is None else None), withheld=beh.withheld(),
                status={**sym.status, **beh.status} if r2 else None)


def run_gate(sym: fp.Symbols, beh) -> dict:
    """Pilot gate (unchanged). R1 form (prereg R1 section 4): refuses any symbol without a fixture label.
    R2 form (prereg R2-G): refuses a required parameter of class 'none' or a missing value; uncertainty never blocks;
    a domain without evidence is reported as withheld (its Guidance effect is not estimated)."""
    miss = sym.missing() + beh.missing()
    label = sym.fixture_label or beh.fixture_label
    if miss and not label:
        raise fp.Unidentified(f"reference path has symbols: {miss}")
    if (sym.fixture_label is None) != (beh.fixture_label is None) and miss:
        raise ValueError("fixtures must be labelled on both parts")
    return _report(sym, beh, miss, label, not miss and label is None)


def missing_split(sym, beh) -> tuple[list, list]:
    miss = sym.missing() + beh.missing()
    return [m for m in miss if not _is_guidance(m)], [m for m in miss if _is_guidance(m)]


def gate_common(sym: fp.Symbols, beh) -> dict:
    """Gate of worlds 0 and A: only the common parameters can block. The report has the same fields as run_gate and is
    identical to it whenever run_gate passes."""
    common, guid = missing_split(sym, beh)
    label = sym.fixture_label or beh.fixture_label
    if common and not label:
        raise fp.Unidentified(f"reference path has symbols: {common}")
    if (sym.fixture_label is None) != (beh.fixture_label is None) and common:
        raise ValueError("fixtures must be labelled on both parts")
    miss = common + guid
    return _report(sym, beh, miss, label, not common and label is None)   # = run_gate's value whenever run_gate passes


def gate_for_world(sym: fp.Symbols, beh, world: str) -> dict:
    """World B needs the common and the Guidance gate (= run_gate); worlds 0 and A need the common gate only."""
    return run_gate(sym, beh) if world == "B" else gate_common(sym, beh)
