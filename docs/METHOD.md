# METHOD.md — the research core in one page

Full text: `docs/proposal/FYP-2026-038_Proposal_v5_EN.pdf` (Chinese: `_ZH.pdf`). Prior-work map and threats:
`docs/PRIOR_WORK.md`. Per-paper notes: `docs/paper_notes/`.

## Problem
Pattern generators fall into two families. Template-based methods (GarmentCode programs driven by
ChatGarment, Design2GarmentCode, GarmentX, NGL, GarmentWeaver) are valid by construction but closed to the
component library. Free-form methods (SewFormer, DressCode, AIpparel, SewingLDM, GarmentDiffusion,
GarmentGPT, PatternGSL, plus dense representations GarmageNet, GarmentImage, LFM, Garment Particles) express
any topology but treat the two sides of a seam as independent outputs. The rules that make a pattern sewable
(seam equality, mirror symmetry, equal dart legs, declared ease) live in program code or in post-hoc repair,
never in the generated object. The only automatic validity metric, simulation success rate, is defined six
different ways across papers and absorbs centimetre seam mismatches as wrinkles.

## Idea
A sewing pattern is a constrained sketch: primitives are panel edges, relations are tailoring rules.
Represent a pattern as free-form panels + an explicit constraint graph from a ten-type vocabulary
(`seam_equal, ease, gather, mirror, dart, dimension, tangent, notch_pair, grain, fold`). A VLM draws roughly
and states the rules, a solver owns the numbers.

## Components
1. **Harvest (R1).** Instrument pygarment so that every interface stitch, mirror copy, dart helper, curve
   projection and body-derived parameter is recorded as a constraint while GarmentCodeData designs are
   re-instantiated from their stored parameters. 115k patterns with program-level constraint annotations,
   self-consistency checked within 0.5 mm. Stretch: FreeSewing as a second program source.
2. **Generator (R2).** Qwen3-VL-8B fine-tuned on image/text -> (rough geometry in PatternGSL-style JSON,
   constraint tokens). Schema-constrained decoding for well-formedness only. Compact mirror mode (half the
   panels + mirror constraints). Metrics: constraint precision/recall, solvability, fidelity after solving.
3. **Solver (R3).** Variables = all vertices and Bézier control points. Arc lengths by Gauss–Legendre
   quadrature with analytic gradients. Damped Gauss–Newton minimum-norm step
   `dx = -W^-1 J^T (J W^-1 J^T + mu I)^-1 g` applied position-based-dynamics style until all hard residuals
   < 0.1 mm. Mirror pairs eliminated. Dependency neighbourhood solved first. Unsolvable sets reported
   (= process-feasibility signal). Editing = change one quantity and re-solve. Precedence pilot on one family.
4. **Compiler + SewCheck (R4).** Allowance by edge role (6/10/13/25–40 mm), corner rules, notch pairs derived
   from seam relations at matching arc-length fractions, grain and fold lines, ASTM D6673 layers, one block
   per piece, provenance on every field. SewCheck T0 structure, T1 cut geometry, T2 seams by declared intent,
   T2g grain, T3 export round trip + CAD import, T4 nesting diagnostic, T5 simulation. SPR = pass(T1 ∧ T2).
5. **Pipeline (D1–D5, sponsor deliverables).** Parser (DXF/JSON), CDT meshing with seam vertex
   correspondence, initial placement, XPBD in Warp (stretch, shear, bending, separate-panel sewing with
   ramp-in, gravity, SDF body collision, spatial-hash self-collision), static criterion 1.5 % / 0.3 mm / 2400
   frames, viewer, report with seam-alignment error.
6. **Evaluation (R5).** E0 spike (harvest coverage, 4B constraint pilot, seam census; go/no-go). E1 fidelity ×
   sewability × coverage vs ChatGarment, AIpparel, SewingLDM, SewFormer, GarmentX (+ geometry-only base,
   + projection repair), pre-registered McNemar on T2 pass n = 2000. E2 50-edit study on harvested patterns.
   E3 solver baselines B0–B3. E4 SSR reliability: seeds, thresholds, simulators (GCD Warp fork, C-IPC, ours),
   kappa/PABAK/McNemar, correlation with SPR. E5 expert calibration (3 pattern makers, >= 150 patterns) and
   blinded seam-level sewing study (4 designs × 2 arms, 8 garments, 2 tailors, >= 150 seams).

## Claims we make and do not make
- We claim sewability by construction for every pattern the solver accepts (all declared relations hold
  within 0.1 mm), not assemblability (sewing order, access) and not fit.
- Every stitch must carry exactly one seam relation; a pattern without one is rejected at the schema level.
- Intent (plain/ease/gather) is declared, never inferred from a measured ratio.
- "First" claims are limited to: first large pattern dataset with program-level constraint annotations
  (to our knowledge), first pattern-level sewability metric evaluated against physical sewing.

## Gates
13 Nov spike go/no-go; 20 Nov vocabulary frozen; 4 Dec solver v1 + eval API frozen; 18 Dec generator v1 +
physical designs frozen; 8 Jan solver v2 + garments at tailors; 22 Jan numbers frozen; 12 Feb internal review;
May 2027 SIGGRAPH Asia submission. Fallback if constraint prediction fails: predict stitches only, infer
equality constraints, paper becomes repair + evaluation study with the constraint dataset as contribution.
