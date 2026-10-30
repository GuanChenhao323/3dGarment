# Architecture

Research core: **sewing patterns as constrained sketches**. A vision–language model proposes rough panel
geometry plus a constraint graph (ten garment relation types), a geometric solver projects the geometry onto
the constraints (sewable by construction), a compiler derives allowance, notches and grain and exports ASTM
D6673 DXF, a deterministic checker (SewCheck) verifies every stage, and an XPBD pipeline drapes the result.
Constraint labels are harvested from the pygarment programs that generated GarmentCodeData. See
`docs/METHOD.md` for the research argument and `docs/PLAN.md` for the schedule.

```
                 R1 harvest                R2 gen                 R3 solver            R4 compile / check
GarmentCodeData ──────────► constraint ───► VLM (Qwen3-VL) ──────► Gauss–Newton ──────► allowance, notches,
+ pygarment                 dataset         rough geometry +       projection           grain, ASTM DXF
                                            constraint tokens      edit = re-solve      SewCheck T0–T5
                                                                        │
                                                                        ▼
                                                       D1–D5 pipeline: parse → mesh → place → XPBD drape → report
                                                                        │
                                                                        ▼
                                           R5 eval: fidelity × sewability × coverage, SSR reliability, physical study
```

## Package map and ownership

| package | role | deliverable | owner (agent) |
|---|---|---|---|
| `sewable/core` | data model: `Pattern/Panel/Stitch`, edge geometry, `ConstraintGraph`, synthetic fixtures, GarmentCode loader | all | FROZEN (integrator) |
| `sewable/harvest` | pygarment instrumentation hooks, GCD re-instantiation driver, self-consistency check, dataset shards, splits | R1 | agent H |
| `sewable/solver` | residuals and Jacobians for the seven solver types, damped Gauss–Newton minimum-norm projection, symmetry coupling, dependency neighbourhood, unsolvable-set report, editing operators, baselines B1/B2 | R3 | agent S |
| `sewable/check` | SewCheck T0–T5 (T2g grain), report format, SPR, independent DXF re-parser audit | R4 | agent C |
| `sewable/compile` | allowance profiles and corner rules, notch derivation from constraints, grain and fold lines, ASTM D6673 writer/reader (pure python, ezdxf optional), round trip, nesting diagnostic | R4 | agent C |
| `sewable/gen` | constraint-token schema and grammar, pattern ⇄ text serialisation, training data builder, SFT (Qwen3-VL + LoRA), inference with schema-constrained decoding, post-processing into `Pattern + ConstraintGraph`, constraint P/R metrics | R2 | agent G |
| `sewable/pipeline` | D1 parser (DXF + JSON), D2 meshing (CDT) + seam vertex correspondence + initial placement, D3 XPBD (Warp kernels + numpy reference), D4 viewer, D5 report | D1–D5 | agent P |
| `sewable/eval` | metrics (Hungarian 2D IoU/CD, stitch F1, 3D Chamfer), baseline converters, E0–E5 harnesses, SSR reliability statistics, manufacturability index, study forms | R5 | agent E |
| `sewable/cli.py` | one entry point `sewable <subcommand>` wiring the packages | all | integrator |
| `sewable/_prototype` | the week-0 prototype (SewCheck, projection Π, allowance, DXF). Read it, reuse what is good, then delete it when the real packages supersede it | — | agents C, S |

## Data flow and file formats
- `Pattern` JSON (`gslm-lite`) and `ConstraintGraph` JSON (`constraint-graph`) are the only cross-package exchange formats (CONVENTIONS.md §9). Every package reads and writes them through `sewable.core`.
- Dataset shards are JSONL (one garment per line) with `split` in `{train, val, test}` by design id and body id.
- SewCheck reports are JSON (CONVENTIONS.md §5). The pipeline report (D5) embeds a SewCheck report plus simulation diagnostics.

## Generator-independent backbone
The solver, compiler and checker accept three pattern sources through the same API:
1. harvested ground truth (`Pattern` + harvested `ConstraintGraph`),
2. published generators' outputs converted by `sewable/eval/baselines` (stitch pairs taken from their output and labelled plain seams via `seam_relations_from_stitches`, no intent inferred from geometry),
3. our generator's output (`sewable/gen` post-processing).
Required fields, supported topologies and the handling of missing information (reject, default, report unknown) are stated in `docs/INTERFACES.md`.

## Dependency policy
- Runnable everywhere: `numpy`, `scipy`, `matplotlib`, `pandas`, standard library.
- Optional, import-guarded, tests skipped when absent: `warp` (D3 GPU kernels), `torch`, `transformers`, `peft`, `vllm`, `xgrammar` (R2), `ezdxf` (alternative DXF backend), `triangle` (CDT), `trimesh`, `statsmodels`, `pygarment` (harvest hooks run against a stub in tests).
- Every optional dependency has a pure-python fallback or a clearly documented "requires X" error, so the whole test suite runs offline with `python -m unittest discover -s tests`.

## Repository layout
```
3dgarment/
  CONVENTIONS.md           interface contract
  README.md                overview, quick start
  pyproject.toml
  docs/                    ARCHITECTURE, INTERFACES, METHOD, PLAN, PRIOR_WORK, PROMPTS, per-package notes
  configs/                 YAML configs (harvest, sft, solver, compile profiles, eval protocols)
  scripts/                 thin CLI wrappers for cluster jobs
  sewable/<package>/       code
  tests/test_<package>_*.py unittest.TestCase suites (also run under pytest)
  golden/                  25 golden patterns (synthetic until GCD access), reports, DXFs
```
