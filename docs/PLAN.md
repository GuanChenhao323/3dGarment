# PLAN.md — schedule, gates, work packages

Project window: 1 Sep 2026 (preparation) → 2 Nov 2026 (core week 1) → 12 Feb 2027 (internal review) →
May 2027 (SIGGRAPH Asia 2027 submission). Four full-time members, compute is ample, public assets only.

## Phases
- **Preparation (Sep–Oct 2026, done).** Literature collection and reading (26 papers with structured notes in
  `docs/paper_notes/`), direction selection with the supervisor, proposal v5 (`docs/proposal/`). Gate 0: proposal
  submitted 30 Oct.
- **Core (15 weeks from 2 Nov 2026).** Critical path: harvest → generator → solver → evaluation. Pipeline D1–D6
  in parallel, meeting the core at evaluation. Because solver, compiler and checker are generator-independent,
  the editing study, verification protocol and dataset are scheduled before the generator result is known.
- **Polish (Feb–May 2027).** Second physical round with 3D scans, stretch items (FreeSewing second program
  source, solvability reward, automated CAD oracle), paper.

## Gates (core weeks)
| date | gate | decision |
|---|---|---|
| 13 Nov (W2) | E0 spike: harvest coverage ≥ 90 % of seams, 4B constraint-recall ≥ 0.8, seam census shows ≥ 10 % plain seams > 3 mm in free-form generators vs < 2 % ground truth | go with constrained-sketch core, else fall back to repair + evaluation |
| 20 Nov (W3) | vocabulary and schema frozen | harvesting at scale starts, solver/compiler interfaces fixed |
| 4 Dec (W5) | solver v1 on harvested patterns, editing study started, eval API frozen, CLO licence ordered, IRB filed | generator training may use the solver in the loop |
| 18 Dec (W7) | generator v1, XPBD sewing on golden set, physical designs + compiler profile frozen | cut files generated, ablation plan fixed |
| 8 Jan (W10) | solver v2, garments at tailors, XPBD robust on 500 garments | main text vs supplementary placement |
| 22 Jan (W12) | numbers frozen | writing starts |
| 12 Feb (W15) | internal review, FYP reports delivered | polishing plan |
| May 2027 | SIGGRAPH Asia 2027 submission | |

## Work packages
- **A — representation, harvesting, generator training** (`sewable/core`, `sewable/harvest`, `sewable/gen`)
- **B — solver, dependency-neighbourhood repair, editing** (`sewable/solver`)
- **C — SewCheck, compiler + ASTM export, CAD campaign, baseline converters, benchmark harness** (`sewable/check`, `sewable/compile`, `sewable/eval/baselines`)
- **D — parser, preprocessing, XPBD, viewer, physical study** (`sewable/pipeline`, E5)

CONVENTIONS.md is the first deliverable and the interface contract. Weekly integration uses a fixed 1K-pattern
regression set (`golden/` grows from synthetic to GCD-sampled).

## Risks and fallbacks (from the proposal, Table 4)
- Harvest covers too few types → restrict vocabulary to the harvestable subset, derive the rest at compile time.
- Model cannot predict constraints → predict stitches only, infer equality constraints (projection repair); paper
  becomes repair + evaluation with the constraint dataset as contribution.
- Predicted sets unsolvable → soft priorities, unsolvable-set reporting, curriculum from few to many constraints.
- "SketchGraphs for garments" critique → garment vocabulary, harvesting, editing, physical sewing are the
  differentiators; state the analogy openly.
- XPBD late → not on the research critical path (Sim A = GCD Warp fork, Sim B = C-IPC as references).
- CAD licence unavailable → manual import of a stratified sample; SPR never depends on commercial software.
- Physical study under-resourced → two tailors booked week 7, ≥ 150 seams, expert ratings as fallback.
