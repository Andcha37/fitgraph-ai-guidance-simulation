# FitGraph AI Guidance: long-term virtual-human simulation (code)

Source code for a graduation research project at Kyung Hee University. The project estimates the
long-term effect of the AI Training Guidance of FitGraph, an ontology- and knowledge-graph-based
personal exercise analytics system, by comparing two futures of the same virtual person:

- world A: FitGraph analytics only
- world B: analytics plus AI Guidance

Both worlds share all exogenous random streams (common random numbers), so the paired difference
B - A isolates the Guidance effect.

## What is in this repository

| Path | Contents |
|---|---|
| `src/fgm/` | Human simulator modules M01-M09 (population setup, plans, analytics response, Guidance decisions, daily events, exposure, 13-state physiology, measurement, weekly controller) |
| `src/fg_reset_physio.py`, `src/fg_reset_engine.py` | State equations (energy balance, skeletal muscle mass, strength law) and the simulation engine |
| `src/fg_r7*.py`, `src/fitgraph_adapter.py`, `r7.ps1` | Integrated runner that connects the simulator to a FitGraph service instance and a chat-based reasoner |
| `src/fitgraph_knhanes_*.py`, `config/knhanes_variables.json` | Analysis code for KNHANES aggregates (runs locally on the researcher's machine; writes aggregates only) |
| `tests/` | Unit tests |
| `docs/fg_r7_start_prompt.md` | Run procedure for the integrated runner |

## What is not in this repository

- No data: no KNHANES raw files and no other raw data.
- No statistics: no fitted parameter files (`calibration/`), no aggregate outputs, no simulation or pilot results (`results/`).

Many modules read fitted parameter files from `calibration/` and `results/`. Those files are not
published, so the full pipeline and the tests that load them do not run from this repository alone
(`py -3.13 -m unittest discover -s tests`). Tests that need no parameter files run as they are.

## Requirements

Python 3.13 with numpy, pandas, scipy, statsmodels, patsy, pyreadstat and SQLAlchemy. The integrated runner also needs a local FitGraph
service instance, which is not part of this repository.

## Data terms

KNHANES (Korea National Health and Nutrition Examination Survey) data are provided by the Korea
Disease Control and Prevention Agency under its user terms. They are not redistributed here.
