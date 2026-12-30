# 3dGarment — constrained-sketch sewing patterns

## Image generation with executable seam relations

[Five-page study](paper/brief.md) · [Paired effects by image and by contour](paper/seam_contrasts.svg) · [Build both versions](paper/generation-build.md)

[Development manuscript](paper/manuscript.md) · [Additional experiments](paper/additional_experiments.md) · [How correspondence affects the seam count](docs/fixed-stitch-cross-results.md) · [Margin training protocol](docs/orbit-training.md)

[Paired 8B results](docs/paired8-results.md) · [Reserved protocol](docs/reserved-e1.md) · [Drawing with a supplied plan](docs/exact-witness-results.md) · [Research log](reports/daily/)

### What has been demonstrated?

Each development comparison includes 500 images. The [reserved 2,000-image test](docs/reserved-e1.md) has no reported outcome.

| Question | Comparison | Finding |
|---|---|---|
| Can the generator produce its own panels, pairs and instructions? | [Independent 8B adapters](docs/paired8-results.md) | Executing Program's instructions passed T2 on 108 images. Raw Geometry passed on 80. Geometry with a training lookup passed on 109. Stitch F1 fell from .6343 for raw Geometry to .6105 for Program. |
| Do the instructions help on a common predicted layout? | [Vector construction and projection](docs/projected-localization-results.md) | Switching from equality to predicted gathers raised signed verification from 92 to 111 and reduced T2 passes from 229 to 181. Neither policy achieved complete correspondence on any of the 42 unfamiliar graphs. |
| Why can those outcomes disagree? | [Unmatched seams](docs/projected-fallback-results.md) and [matched failures](docs/projected-match-cross-results.md) | Of 81 T2 losses for predicted gathers, 39 came solely from checking unmatched joins as equal. In the other 42, all 116 failed matched seams met the model's own requests. |

The [fixed drawing comparison](docs/context-results.md) separates satisfying a reference seam from recovering its intended operation. The [stronger Vector controls](docs/projected-lookup.md) test which gains require predicted locations or learned gather ratios. [Replay the controls](docs/projected-lookup-replay.md) using the sealed server inputs.

### Draw from one local image

Use the [single-image command](docs/image-to-stitch.md) with the local Qwen3-VL-8B backbone and one trained adapter. It runs the development grammar, saves rejected prefixes and exports initial and projected patterns with the corresponding constraints. The CPU input check does not require an assigned GPU. The repository contains no trained weights.

### Run a seam program on CPU

From the checkout root with Python 3.10+, NumPy, SciPy and PyYAML installed, choose a new output directory and run

```sh
python -B scripts/project_stitch_program.py examples/stitch_program/program.json --reference examples/stitch_program/reference.json --out replay
python -B -m sewable.cli check replay/predicted.pattern.json
```

Both projections satisfy their own requests on this synthetic curved sleeve. Only the directed gather passes the independent reference. The [walkthrough](docs/stitch-program-replay.md) explains the native patterns, sidecars, tolerances and warnings. This runs the paired 8B study's postprocessor from a decoded output. It requires no weights or private data.

### Rebuild the paper

Run `python -B paper/build_generation.py generation.pdf` with PyMuPDF, pdfLaTeX and the acmart class installed. See the [reproduction guide](paper/reproduction.md), [timing comparison](docs/timing-rematch-results.md) and [panel correspondence diagnosis](docs/timing-assignment-results.md). The [earlier study](paper/stitch_program.md) has a separate six-page build in `scripts/build_seam_paper.py`.

## Development experiments

[Cutting before and after projection](docs/cut-route-results.md) · [Conditional execution](docs/cut-cascade-results.md) · [Boundary supervision](docs/chord-frame-results.md) · [Structure sensitivity](docs/route-clusters-results.md). On 500 Vector drafts, using a second projection only after a cutting failure reproduced every early-priority result in 580 calls. The two budgets favored predicted gathers over equality on the same 22 designs and lost on the same one. Four of 325 target structures showed net gains.

[Where those gains were possible](docs/gather-opportunity-results.md). Of 338 designs requiring gathers, 78 retained complete signed matches on the neutral draft. The solver verified 22 of these with predicted gathers and 34 with the reference gathers. Only one of 95 gather-bearing designs with unfamiliar contours reached this comparison.

[Do learned amounts matter?](docs/neutral-lookup-results.md) On 500 neutral Vector drafts at 10 mm, predicted commands and a local lookup both verified 85 garments. Fixing predicted gathers to 1.10 verified 84. For the 2,463 reference gathers at other ratios, [strict local passes](docs/stable-gather-results.md) were 86, 35 and 11 respectively. The denominator includes 1,314 missing matches.

[Can the solver satisfy every generated request?](docs/motion-stages-results.md) Training with shared endpoint motion produced 478 self-compliant projections on 500 Vector drawings. [Independent grading](docs/shared-budget-results.md) found incomplete initial correspondence on 292 of those 478. The two training penalties tied at 112 signed verifications.

[Instruction recovery and digital transfer](docs/role-capacity-results.md). On 500 shared image-generated drawings, increasing the vertex limit from 10 to 30 mm added ten joint successes. Staging the same 30 mm did not change those successes. Three of the ten survived both DXF and mesh conversion. A follow-up correction retained eight on this selected group. The same-design XPBD reference did not remain on the body.

[Regional counts and panel graphs](docs/design-cues-results.md). On 42 development images with unseen graphs, supplying 32 reference counts raised graph matches from six to 34. Only nine had exact signed contours. The automatic predictor identified two correct missing values on 18 selected failures. Neither value alone corrected the graph.

[Execution on common drawings](docs/role-drawing-results.md) · [Graph supervision](docs/graph-normalization-results.md) · [Description effects](docs/description-effects-results.md). On 337 images with descriptions, restoring the text to the same fitted predictor gained 42 correct panel graphs and lost 17. Combining two models recovered 336 graphs on all 500 images but only four of 42 unseen graphs. These structure tests precede geometry generation and seam execution.

[Image-selected request vectors](docs/bundle-projection-results.md) · [Coverage limits](docs/neighbor-support-results.md) · [Working paper](paper/stitch_program.md) · [Daily record](reports/daily/2026-12-18.md). On 500 fixed development drawings, six new programs produced two joint successes. Five lost programs cost four joint successes. The original model remains the control.

[Partner ambiguity](docs/partner-inventory-results.md) · [Operation flags](docs/partner-flags-results.md). With the correct panels, 47 of 59 adjacency errors involved two configurations seen in training. Three garment-wide flags recovered 17 of the 47, matching the shifted control, and caused 63 losses across 500 designs.

[Redrawing alternate graphs](docs/redraw-results.md) · [Partner errors](docs/presence-mass-results.md) · [Daily record](reports/daily/2026-12-18.md). Of 303 unresolved designs, 184 had incorrect panel graphs. A common drawing network verified four of the 13 correct alternative graphs. The experiment missed the threshold for learning a selector.

[Initial ease and independent verification](docs/typed-construction-results.md) · [Working manuscript](paper/stitch_program.md) · [Daily record](reports/daily/2026-12-17.md). Allocating the same total excess by predicted seam support gained six verifications over uniform scaling in 500 designs. Both recovered the same 92 joint successes. Choosing the best of eight schedules for each design could reach only 92.

[Exchanging programs on fixed drawings](docs/program-exchange-results.md) found a small image-specific effect concentrated in six groups. [Execution limits](docs/program-capacity-results.md) and [training quantiles](docs/amount-resolution-results.md) identify numerical precision as a constraint. [Learning panel combinations](docs/incident-learning-results.md) missed the threshold for another blind decode.

[Graph selection limits](docs/choice-separation-results.md) · [Blind comparison](docs/second-choice-results.md) · [Feasible alternatives](docs/local-recombination-results.md). Of 42 panel graphs absent from training, 23 were feasible with second choices and seven were selected without the target. [Joint image voting](docs/incident-votes-results.md) recovered seven as well.

[Three training seeds](docs/typed-repeat-results.md) show consistent gains in local instruction recovery on generated pairs. The [structural effect](docs/typed-links-results.md) varies across fits. The [fixed drawing comparison](docs/typed-transfer-results.md) found three joint gains and one loss against a conditional training lookup. The five-page paper below predates these experiments.

[Five-page development paper](paper/freeform.pdf) · [Reproduce the figures](paper/freeform-reproduction.md) · [17 December log](reports/daily/2026-12-17.md)

The [closure experiment](docs/closure-feedback-results.md) improved compliance with the predicted instructions without changing independent verification. The [planner audit](docs/t2-reversal-results.md) and [paired 8B audit](docs/t2-8b-results.md) measure how unmatched seams affect the comparison.

The [16 December log](reports/daily/2026-12-16.md) covers 500 image-conditioned drawings. [Instruction recovery](docs/joint-ease-results.md) and [solver execution](docs/execute-ease-results.md) use the same gather decisions. A [separate experiment](docs/neutral-joint.md) asks each policy to predict every operation before projection.

In the [size edit test](docs/panel-edit-screen-results.md) a point prediction allowed 19 invalid edits. [Checking the required amount](docs/edit-permission-results.md) admitted 16 additional valid edits over the original screen, all from just four parents. The [DXF and rest mesh checks](docs/permission-transfer.md) follow those same proposals.

The [contour reassignment study](docs/contour-domains.md) tests whether the generated panels could carry every target seam if the model could replace its entire stitch list. The [shared amount study](docs/shared-amounts.md) tests numerical decisions separately on the original generated addresses.

The [panel plan experiment](docs/planned-stitches.md) trains both stitch decoders on the same per-panel counts, then tests how well they connect panels when those counts come from an image. It reports changes in sewing order and free-edge subdivision separately.

On 388 development images, the [timing experiment](docs/design-scalar.md) compares a single design-level gather ratio with local amounts. The [parameter sharing study](docs/gather-bindings.md) tests which gather instructions can use one variable and traces errors when their values are combined. Both studies distinguish blind predictions from reference-assisted diagnostics.

The [first paired 8B results](docs/gather-bands.md) trace incomplete stitch lists and a design on which the generated program can be satisfied while every reference gather fails. This analysis covers the first eight development images.

Research code for FYP-2026-038 ("Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD")
and its research extension, **sewing patterns as constrained sketches**, targeting SIGGRAPH Asia 2027.

This research branch tracks [daily experiments](reports/daily/). The [14 December log](reports/daily/2026-12-14.md) links the [contact-guided search](docs/contact-guidance.md) to the [local ease experiment](docs/local-ease.md). Both studies use the same 388 development images. The scripts and aggregate results are in this branch. Training data, per-design predictions and model weights stay on the research server.

The [free-form generation draft](paper/stitch_program.md) tracks image-to-pattern experiments. See [joint boundary prediction](docs/joint-free-runs.md) for the candidate and selection tests, and [gather controls](docs/pair-readout.md#does-a-predicted-gather-need-its-own-ratio) for the learned and constant ratios. The [gather distribution study](docs/gather-distribution.md) separates ratio prediction from conflicts between seams. These studies use 500 development designs. See [simultaneous projection](docs/protected-projection.md) for the independent seam checks and [visual retrieval](docs/frozen-vision.md) for candidate support. The [correspondence audit and count experiment](docs/remaining-counts.md) examine when generated stitch pairs can match the target. The 2,000-design paired test remains open.

The [ease study](docs/ease-completion.md) compares program supervision against eleven geometric thresholds on the same free drawings. It separates the effect of recording an allowance from executing it in the solver.

The [instruction audit](docs/rule-recovery.md) tests whether a generated drawing carries the correct donor and amount even when it passes the geometric checks. It compares explicit instructions with estimates from lengths and training layouts.

The [paired validation protocol](docs/paired-validation.md) separates image generation from a check that submits the exact validation targets to the same evaluator. It also describes a separate correction for declared ease.

The [8B decoding pilot](docs/stitch-prefix-pilot.md) tests whether checking edge references during generation improves agreement with target seams. It includes reproduction commands and the training protocol for the paired development runs.

The [structural controls](docs/structural-closure.md) show how many verified designs a lookup of training layouts can explain. The [figure](paper/structural_results.svg) separates local seam improvements from exact recovery of new boundary graphs. The [selection study](docs/ratio-selection.md) tests whether checking the model's own seams protects independent design requirements.

The [gather conflict study](docs/ratio-set-coverage.md) tracks which predicted instructions can coexist with the independent drafting requirements. It compares two ways of proposing up to five programs per design on the same closed geometry. Both keep the original prediction first. The [daily research log](reports/daily/2026-12-14.md) records the experiment and its input restrictions.

The [paired vertex study](docs/stitch-vertex.md) tests whether geometry from the opposite panel helps draw a seam. The [cut checks](docs/cut-panels.md) examine displacement limits when switching panels. The [sewing order experiment](docs/port-stream.md) separates stitch prediction from the number of unstitched edges.

The [panel supervision study](docs/part-auxiliary.md) compares raw generation, equality projection and predicted gather instructions on the same 500 development images. Its [figure](paper/part_aux.svg) distinguishes T2 passes from whole-design verification. The study includes checks that run on the published tables alone.

The [dated research log](reports/daily/) records each day's hypotheses, experiment settings, outcomes and open questions. Entries link to the per-design evidence and include changes of method after failed tests.

For independently editable left and right sleeve gathers, the [sleeve-record tool](scripts/apply_sleeve_record.py) saves original side flags and fullness readings in one or two bytes per garment. Its receiver takes the damaged paper, shared current template, body and record, then writes repaired and edited native paper patterns. See the [commands and test protocol](paper/reproduction.md#applying-a-saved-sleeve-record). For a unilateral gather that may be reduced later, the [reduction tool](scripts/apply_gather_reduction.py) separates the original one-byte record, repair, and a later edit into independent commands. It supports a shared menu of reductions or a one-bit reply when the recorded interval straddles the requested cutoff. [Usage and reproduction](paper/reproduction.md#reducing-a-gather-after-handoff).

A vision–language model draws rough panel geometry and states the tailoring rules as a constraint graph
(`seam_equal, ease, gather, mirror, dart, dimension, tangent, notch_pair, grain, fold`). A geometric solver
projects the geometry onto the constraints and tests the resulting pattern against the declared tolerances. A compiler
derives seam allowance, notches and grain and exports ASTM D6673 DXF. SewCheck verifies every stage. An XPBD
pipeline drapes the result and reports seam-alignment error. Constraint labels are harvested from the pygarment
programs behind GarmentCodeData.

## Sleeve repair from a draped observation

The research branch tests when a longer sleeve cap expresses gathering and when the cap should be shortened to match its armhole. A native pattern and an independent observation of the intended garment are the inputs. The method simulates two actions, compares their drapes near the affected seams, then exports the selected repair and a requested fullness edit. The study covers registered, bilateral GarmentCode sleeve patterns. The [manuscript](paper/main.tex) and [experiment instructions](paper/reproduction.md) report the supported cases and failures.

When the author’s alternatives are a plain sleeve and a 1.20 gather, the [width-based receiver](scripts/receive_sleeve_width.py) takes the incoming native file, arm length and one measurement across the intended right front sleeve. It writes a native repair that can be reopened for a subsequent edit. The [measurement and replay instructions](paper/reproduction.md#within-design-transverse-calibration-and-file-based-repair) give the station locations, rounding rule, inputs and command.

On the research server, use the pinned GarmentCode and Warp environment described in the experiment instructions. Supply cloth points in the shared body frame as a NumPy array with shape `(N, 3)` in millimetres. The reported sparse experiments sample 2,000 points. The body measurement file uses GarmentCode's native centimetres. Keep the work and output directories on private writable storage.

```bash
python scripts/resolve_sleeve_from_drape.py \
  --pattern /path/to/garment_specification.json --body-measurements /path/to/body.yaml \
  --points-mm /path/to/cloth_points.npy --edit-factor 1.1 \
  --config /path/to/native_sim.yaml --texture /path/to/fabric_texture.png \
  --system-dir /path/to/native_system --work ~/sim_outputs/sleeve_candidates \
  --out ~/sim_outputs/sleeve_query
```

For cached runs, supply `--keep-simulation` and `--repair-simulation` with their native `result.json` files in place of the three simulation options. The resolver checks each candidate pattern hash and the shared material configuration. It scores the original keep and anchored-equality candidates, then applies the selected intent with the cuff-aware, neighbor-preserving editor to the millimetre-rounded paper geometry. The output contains the candidate distances, number of points in the 50 mm sleeve region, solver diagnostics, and native patterns under `repair/` and `edit/`. A tie or an empty observation region yields an undecided result. Simulated shapes and geometric checks provide different evidence from a sewn sample.

Use `--cad-precision native` to apply the two-action decision directly to the original paper coordinates. A keep decision then preserves the input pattern, including its original curve controls. The two simulated scoring candidates stay identical to the published two-action comparison.

Use `--action-set gather-and-error` when all four sleeve-cap halves may have received a further 20% length increase on top of the intended gathering. This experiment simulates three actual cuts from the common input. The output action `keep` retains the cut, `repair` equalizes the cap to the armhole, and `reduce` removes the added fraction by dividing the observed cap lengths by 1.20. The requested fullness edit is relative to the selected repaired cut. This mode uses native coordinates by default. For a fresh trial, choose a separate work directory for its candidate patterns. To reuse all three simulations, also supply `--reduce-simulation`.

Adding `--staged-equality` includes a second way to reach equality. It first removes the suspected expansion, then fits the cap to the armhole. This can change the outline even when the two final sewing lengths agree. The result records the selected candidate in `action` and the corresponding keep, reduce or equality decision in `seam_action`. A fully cached comparison also takes `--staged-simulation`.

## Preserving or reversing a native waistband grade

At import, save a one-byte record from the native GarmentCode pattern. At receipt, provide the operation history and, for a mistaken substitution, the original avatar measurements. Use a new destination for each output.

```sh
sewable band-record source.json -o band.bin
sewable band-receive received.json --operation authorized -o kept.json
sewable band-receive received.json --operation substitution --record band.bin --body body.yaml -o restored.json
```

An authorized edit preserves the input bytes. For a substitution the receiver reconstructs the earlier height from its half-millimetre residue, uses a stored pivot bit for placement, and reads the attached skirt or trouser panels to recover the grade. Pair the record and avatar with the same design. The replay covers straight native bands, fixed panel correspondence and height changes up to 10 mm in either direction. The operation history comes from the caller.

## Repairing a received pattern from an import record

The rectangle-repair experiment accepts the generator's observed geometry JSON (integer millimetres, stable panel and vertex addresses). At import, give the source geometry and a design identifier. At receipt, use the same identifier, the received geometry and the predicted constraint program. The receiving command writes a new `gslm-lite` pattern in millimetres.

```sh
python scripts/receive_rectangle_repair.py record source_geometry.json --design garment_01 -o import.bin
python scripts/receive_rectangle_repair.py repair received_geometry.json --design garment_01 --record import.bin --prediction program.json -o repaired.json
```

By default the receiver chooses single-corner recovery or a four-corner fit from the stored coordinate checks and rectangle marks. Use `--editor fit` to fit rectangular side lengths while protecting the model's compatible gather ratios within a factor of 1.05. This option applies to cuts with stable stitching topology and the same panel coordinate frame. The record carries a 20-byte version and design/topology header plus the packed checks and marks. The command reports actual bytes and the selected editor.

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

For an incoming 1.20 sleeve and five candidate fullness settings, the [flat-pattern receiver](scripts/receive_flat_sleeve_sites.py) selects one or two tape positions, accepts their readings, and writes the repair if a single candidate matches. The [replay instructions](paper/reproduction.md#five-candidate-flat-sleeve-receiver) describe the required measurements.

## 17 December 2026

The [policy comparison](docs/neutral-joint-results.md) and [movement diagnostic](docs/neutral-radius-results.md) separate missing seam correspondences from geometric infeasibility. The [new allocation study](docs/cone-allocation.md) moves the operation predictions into contour construction. The [assembly replay](docs/permission-transfer.md) traces the four parents and their 16 additional edits through closure and loading. See the [research log](reports/daily/2026-12-17.md).

The [correspondence audit](docs/neutral-correspondence-results.md) tests whether a different assignment could rescue unmatched designs. The [paired allocation results](docs/order-allocation-results.md) show how often removing an endpoint obstruction translates into correct lengths.

The [independent allocation results](docs/cone-allocation-results.md) compare seven generators on 500 images. See the [field substitution study](docs/cone-field-results.md) and [decoder test](docs/window-results.md) for the gap between correcting instructions with and without references. The [complete panel graph audit](docs/full-incidence-results.md) extends the historical 34 novel targets to all 42 in this cohort.

On the 42 novel targets, the [privileged count and degree comparisons](docs/profile-conditioning-results.md) locate a structural limitation. The [next image-only test](docs/profile-prediction.md) asks whether the frozen predictions can supply the missing information.

The [image-only results](docs/profile-head-results.md), [weight bound](docs/profile-obstruction-results.md), [alternative supervision](docs/profile-rival-results.md) and [visual neighbor study](docs/profile-neighbor-results.md) show how much of the privileged gain survives at inference.

In the [whole-design edit audit](docs/design-edit-results.md), just four of 30 newly recovered programs improved agreement on the complete set of proposed edits.

The [numerical request study](docs/amount-selection-results.md) traces candidate rankings through independent instruction checks and geometric execution on the same 500 generated drawings.

The [regional image comparison](docs/quadrant-results.md) measures how many target graphs can be built from the model outputs and how often blind recombination selects them.

The [ease allocation experiment](docs/construction-anchor-results.md) measures the effect of choosing where to put extra seam length during drawing, holding final instructions and total targeted excess fixed in the location comparison.
