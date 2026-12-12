"""FG-RESET-001-R6-M: the research system split into 9 modules (docs/fg_reset_001_r6_architecture.md).

M01 m01_population          initial person (C, X0, person parameters)
M02 m02_base_behaviour      pi0: weekly base plan
M03 m03_analytics_response  piA: Analytics provider, plan revision, self plan
M04 m04_guidance            K_G (world B only): Guidance provider, decisions, plan change, adherence evaluation
M05 m05_execution           K_exec: actual daily events
M06 m06_physio_input        Phi: 7-day windows -> physiology input u
M07 m07_physiology          F: 13-state one-day ODE step
M08 m08_observation         h: FitGraph records, record e1RM, evaluation-only test
M09 m09_controller          simulate_world: order, state hand-over, traces, outputs
Support: contracts (types, units, constants), gates (common / Guidance).
The modules move or wrap existing functions; equations, probabilities, parameters, CRN keys and order are unchanged.
"""
