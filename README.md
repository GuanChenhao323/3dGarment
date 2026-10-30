# 3dGarment — constrained-sketch sewing patterns

Research code for FYP-2026-038 ("Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD")
and its research extension, **sewing patterns as constrained sketches**, targeting SIGGRAPH Asia 2027.

A vision–language model draws rough panel geometry and states the tailoring rules as a constraint graph
(`seam_equal, ease, gather, mirror, dart, dimension, tangent, notch_pair, grain, fold`). A geometric solver
projects the geometry onto the constraints, so every accepted pattern is sewable by construction. A compiler
derives seam allowance, notches and grain and exports ASTM D6673 DXF. SewCheck verifies every stage. An XPBD
pipeline drapes the result and reports seam-alignment error. Constraint labels are harvested from the pygarment
programs behind GarmentCodeData.

## Layout
| path | content |
|---|---|
| `CONVENTIONS.md` | interface contract (units, loops, stitches, tolerances, constraint vocabulary, provenance) |
| `docs/METHOD.md` | the method in one page |
| `docs/ARCHITECTURE.md`, `docs/INTERFACES.md` | package map, ownership, frozen signatures |
| `docs/PLAN.md` | schedule, gates, work packages, risks |
| `docs/PRIOR_WORK.md`, `docs/paper_notes/` | 26-paper map with threats and differentiators, per-paper writing/method notes |
| `docs/proposal/` | proposal v5 (EN, ZH) |
| `docs/PROMPTS/` | hand-off prompts for the executor (Opus) and the supervisor (Fable) sessions |
| `sewable/core` | data model: pattern, geometry, constraint graph, synthetic fixtures, GarmentCode loader |
| `sewable/harvest` | constraint harvesting from pygarment (R1) |
| `sewable/solver` | Gauss–Newton constraint solver, editing, baselines (R3) |
| `sewable/check`, `sewable/compile` | SewCheck T0–T5, compiler, ASTM D6673 export, nesting diagnostic (R4) |
| `sewable/gen` | serialisation, SFT data, Qwen3-VL LoRA training, inference, constraint metrics (R2) |
| `sewable/pipeline` | parser, meshing, placement, XPBD (Warp + numpy), viewer, report (D1–D5) |
| `sewable/eval` | metrics, baseline converters, E0–E5 protocols, reliability statistics, manufacturability index (R5) |
| `tests/` | `python -m unittest discover -s tests -t .` (pytest-compatible) |

## Quick start
```bash
pip install -e .[dev]                 # offline core: numpy, scipy, pyyaml (+ matplotlib, pandas)
pip install -e .[sim,ml,cad,stats]    # server: warp-lang, torch/transformers/peft, ezdxf, statsmodels
python -m unittest discover -s tests -t .
python scripts/run_pipeline.py golden/synthetic/bodice_sleeve.pattern.json out/
```
Every package has a `docs/<package>.md` with its design, what is verified offline, and the server-side checklist
(real pygarment class names, GarmentCodeData layout, Warp, GPUs).

## Rules that are not negotiable
Sewing intent is declared, never inferred from a measured length ratio. Every stitch carries exactly one seam
relation or the pattern is rejected. Every derived or configured field carries its provenance. Splits are by
design id and body id. SPR never depends on commercial software or on a simulator.
