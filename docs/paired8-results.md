# Generated stitch instructions on 500 development images

**The program model improves paired T2 over raw geometry. A training-only lookup on geometry drawings reaches the same number of verified designs.** This is a development result. It includes the first eight decoded images and leaves the proposal's 2,000 paired test inputs untouched.

![Pass counts and paired differences for the image experiment](../paper/paired8_development.svg)

## Independent generation and evaluation

Each [8B adapter](paired-validation.md#paired-image-inference) receives the same image and prompt and generates its own panel boundaries and stitch pairs. We compare raw geometry, equal-length projection, and execution of predicted instructions. Procedure looks up drafting declarations by the generated stitch address in a [table fitted to 10,000 training designs](instruction-capacity.md). Neither predictor sees validation declarations. The independent evaluator transfers reference declarations to matched stitches and uses equality on unmatched stitches. The declared controls give the solver access to this transfer and serve only to diagnose errors.

Paired T2 requires a match, evaluation of every generated stitch and a passing structural and seam check. **Strict** additionally requires a complete initial pairing. **Verified** also requires no cutting failure, directed residuals within 3 mm and unchanged, directionally valid correspondence after rematching. **Joint** below requires verification, recovery of every reference instruction within tolerance and satisfaction of the method's own requests. The older [generation table](../reports/paired8_generation_scores.csv) uses a two-condition joint field without the last check. We use the [lookup](../reports/paired8_lookup_scores.csv) and [exchange](../reports/paired8_exchange_scores.csv) tables for three-condition joint counts.

| Drawing | Policy | T2 | Strict | Verified | Joint | Mean IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Geometry | Raw | 80 | 64 | 59 | — | .6822 | .6343 |
| Geometry | Equal | 102 | 68 | 65 | 34 | .6785 | .6264 |
| Geometry | Procedure | 109 | 81 | 76 | 63 | .6802 | .6267 |
| Program | Raw | 83 | 61 | 58 | — | .6739 | .6173 |
| Program | Equal | 96 | 61 | 59 | 32 | .6703 | .6129 |
| Program | Procedure | 104 | 76 | 73 | 58 | .6719 | .6097 |
| Program | Emitted | 108 | 78 | 76 | 64 | .6712 | .6105 |
| Geometry | Continued, two adapters | 114 | 81 | 78 | 69 | .6796 | .6278 |
| Geometry | Declared, diagnostic | 128 | 99 | 97 | 97 | .6809 | .6242 |
| Program | Declared, diagnostic | 122 | 90 | 88 | 88 | .6729 | .6069 |

All rows retain 500 inputs. Geometry and Program had 26 and 32 generation rejections, 10 and 11 additional outputs without any match, and 141 and 126 complete initial correspondences. They matched 7,823 and 7,632 of 14,266 reference requests. Emitted instructions repaired 332 seam failures and introduced 140 on the fixed map. That map differs across generators.

## What drives the difference?

[Paired differences](../reports/paired8_generation_contrasts.csv) use 10,000 bootstrap samples of designs with seed 1212 and percentile 95% intervals. The exact two-sided sign test on discordant binary outcomes is unadjusted. These development comparisons include diagnostics chosen after inspecting outcomes.

- Against raw Geometry, Program with emitted instructions gains 37 and loses 9 T2 passes, +5.6 percentage points [3.0, 8.2]. Mean stitch F1 falls by .0238 [−.0462, −.0020] and IoU by .0110 [−.0290, .0063]. The [paired paths](../reports/paired8_partition.csv) give +3 from switching raw drawings, +13 from equality on Program, then +12 from using emitted instructions. Only 14 of the net 28 extra passes remain as a net advantage under Strict.
- Against Geometry with equality, Program gains 31 and loses 25 T2 passes, +1.2 points [−1.8, 4.2]. Against Geometry with Procedure it gains 19 and loses 20, −0.2 points [−2.6, 2.2]. Both verify 76 designs, with 61 in common and 15 unique to each. The [verification difference](../reports/paired8_lookup_pairs.csv) is 0.0 points [−2.2, 2.2]. These intervals allow a small effect in either direction.
- On **identical Program drawings**, emitted instructions verify 17 more than equality (20 gains, 3 losses) and three more than Procedure (5 gains, 2 losses). The latter difference is +0.6 points [−0.4, 1.6]. Joint improves by six over Procedure, with no losses. The emitted sequence recovers fewer individual instructions (6,557 versus 6,604).
- On **identical Geometry drawings**, [Continued](generated-continuation.md) makes an additional image pass with the program adapter. Versus Procedure it gains five verified designs and loses three, [a difference](../reports/paired8_readers.csv) of +0.4 points [−0.6, 1.6]. It uses both trained adapters and a larger inference budget.

[Coverage](../reports/paired8_generation_capacity.csv) remains the main limitation. Of 111 designs whose oriented contour graph was absent from training, neither arm achieves any complete initial pairing. The subgroup measures graph novelty within the source corpus. It cannot establish coverage outside the component library. Even with the correct transferred declarations, strict success is zero in this group.

## Exchanging instructions on complete drawings

We replayed the original solutions on every complete drawing with a 10 mm L1 displacement cap. One intervention substitutes the entire declaration wherever the type or donor is wrong. A second changes only values where both roles already agree. Both use reference information. The first also changes numbers on the affected requests, so it cannot isolate a pure type effect. Counts below cover complete inputs only.

| Drawing | Complete | Predicted verified | Replace mismatched roles | Replace values | Replace all |
|---|---:|---:|---:|---:|---:|
| Program | 126 | 76 | 82 (+6/−0) | 82 (+9/−3) | 88 (+15/−3) |
| Geometry with continuation | 141 | 78 | 88 (+10/−0) | 87 (+11/−2) | 97 (+21/−2) |

The sets rescued by the two single interventions are disjoint in each arm. After replacing everything, [the first failed check](../reports/paired8_failures.csv) is directed residual above 3 mm on 33 Program and 39 Geometry drawings, then T2 on four and five, then rematching on one and zero. No solve raised an error. A residual after this solver does not prove geometric infeasibility.

Of 303 images with at least one declared gather ratio different from 1.1, only 37 Program drawings are complete. One verifies with its predictions and 11 with all declarations. Twenty-five of those 37 still exceed the residual tolerance with declarations. Across **all** 500 inputs, the model recovers 45 of 675 matched nonmodal gathers out of 2,463 requested. [Replacing 2,114 predicted amounts](../reports/paired8_constant_scores.csv) on 267 designs by 1.1 changes verification from 76 to 75. The aggregate success rate alone offers weak evidence of learning numerical design intent.

**Next decision.** Separate missing panel and edge capacity from wrong pairings before expanding the evaluation. Program loses 104 designs to missing panels and 45 to insufficient edges after 32 rejections. Test a generation intervention that allocates enough boundary slots before committing stitches, with identical image access and decoding budget. Require more complete correspondences, report fidelity and unseen coverage, and rerun the trained lookup on the resulting drawings. For fully paired drawings, first distinguish demonstrably unreachable residuals from recoverable solver errors using the existing [bounds](gather-bands.md). Keep these oracle diagnostics outside the predictor.

## Reproduction

Follow [paired generation](paired-validation.md), [continuation](generated-continuation.md) and [address projection](instruction-capacity.md) to create the sealed inputs. Validation denotes the full prediction directory, Continuation its completed continuation audit, Lookup the canonical generated address grade, Data the paired split, Refs the private validation references and Exchange a fresh home directory. Use the research environment at the repository root.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/partition_paired_t2.py "$Validation" | cmp - reports/paired8_partition.csv
args=("$Data" "$Validation" "$Refs" "$Continuation" "$Exchange")
python -B scripts/exchange_generated_instructions.py "${args[@]}" --first
python -B scripts/exchange_generated_instructions.py "${args[@]}"
cmp "$Exchange/all/scores.csv" reports/paired8_exchange_scores.csv
readers=("$Validation" "$Continuation" "$Lookup" "$Exchange")
python -B scripts/compare_paired_readers.py "${readers[@]}" | cmp - reports/paired8_readers.csv
python -B scripts/compare_paired_readers.py "${readers[@]}" --failures | cmp - reports/paired8_failures.csv
python -B -m pytest -q -p no:cacheprovider tests/test_paired8_development.py
python -B scripts/plot_paired8_development.py
```

The public tables use the prefix `paired8_`. Generation and lookup come from the corresponding sealed all-design tables. Additional audits cover [amounts and execution](paired-amounts.md), [prefix closure and domains](contour-domains.md) and [gather feasibility](gather-bands.md). Input records, images, model outputs, references, coordinates and individual scores remain private.

## Rehearsal of the paired endpoint on 15 December

The submitted proposal (R5, page 10 and section 5, page 23) specifies 2,000 paired inputs. The primary contrast uses Program with its predicted instructions and Geometry without projection. Geometry with equal-length projection is a separate control. The [paired driver](../scripts/paired_endpoint.py) keeps the two 8B adapters, image prompt, grammar, batch size of eight, 8,192-token cap and checker of this development comparison. The three smaller drawing models share a predicted graph and address a different question.

The audit reads the saved reservation metadata and the development records. It verifies both trained adapters against the development protocol, replays each raw response through the appropriate grammar, and checks all 126 batch hashes and 3,500 score rows against the saved summaries. It does not rerun model inference or geometric scoring. It reproduces 108 versus 80 passes in 500 pairs, with 37 gains and 9 losses. Resampling paired differences 2,000 times with seed 0 gives +5.6 percentage points [3.0, 8.2]. The two-sided exact McNemar value of 0.00004056 is descriptive on this repeatedly examined development set.

Use the research checkout at its root and the environment above. Study is the private 8B study root, Fits contains the two training receipts and Validation is the 500-image prediction directory.

```bash
python -B scripts/paired_endpoint.py "$Study" "$Fits" "$Validation" audit
python -B -m pytest -q -p no:cacheprovider tests/test_{paired_endpoint,partition_paired_t2,decode_paired_development,paired8_development}.py
```

The [synthetic rehearsal](../tests/test_paired_endpoint.py) replaces model generation and reference construction. Missing the last batch in one arm blocks scoring before the reference is opened. Restoring it gives 250 batches per arm and keeps all 2,000 pairs even when every response fails. No reserved prediction or score was used.

### Interpretation before a real run

- The [reservation](../scripts/reserve_stitch_program_test.py) removed 732 previously exposed designs and 1,878 screened by a sleeve condition, with 228 in common. It selected 2,000 of the remaining 3,350 by salted hash. Report this selection bias and keep the screened group separate. Unseen structure within the generator's data does not measure coverage outside the component library.
- The driver has separate geometry, program and grade modes. There is no option for a smaller test subset. Both complete streams must pass validation before the reference file is opened. Invalid generations and rejected programs contribute zero to their respective primary outcomes. Missing batches block aggregation. Reference-assisted projection is diagnostic only.
- The [statistics template](../sewable/eval/stats.py) describes a pre-generation harvest consistency exclusion above 0.5 mm. The reservation code has no such explicit step. Verify upstream eligibility or document the deviation before interpreting a run as a replication. Do not remove cases after observing outcomes. The local solver makes a bounded projection and can return the input unchanged. It has no numerical convergence certificate. Report unchanged outputs, explicit solver failures and residual failures separately.
- The primary comparison alone cannot establish an advantage over projection or the training lookup. Retain both controls, full correspondence checks, shape fidelity, stitch F1 and the independent recheck after solving. The driver does not supply a commercial CAD check, 3D evaluation or coverage beyond the library.

## Sensitivity to harvest consistency

The [shard writer](../sewable/harvest/dataset.py) makes the harvest screen optional. The private full-build summary records 63,700 all-pass garments among 231,153 retained. The [freeze](data_card_freeze.md) retained declared rules with provenance flags. The original 0.5 mm harvest check measures constraints on the source pattern before serialization. It is distinct from T2 on generated patterns.

We [reconstructed](../scripts/audit_harvest_eligibility.py) the screen on unrounded development shards, joined by both design and garment and verified each stitch count. The [aggregate rows](../reports/paired8_eligibility.csv) partition the same predictions after the fact. They do not estimate the eligible fraction on the reserved inputs.

| Harvest check | Designs | Stitches per design | Geometry raw | Geometry equal | Geometry lookup | Program emitted | Verified lookup / emitted |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 500 | 28.5 | 80 | 102 | 109 | 108 | 76 / 76 |
| All constraints pass | 161 | 15.5 | 54 | 48 | 60 | 60 | 48 / 46 |
| At least one failure | 339 | 34.7 | 26 | 54 | 49 | 48 | 28 / 30 |

All 339 failures included a seam constraint. Two also failed another constraint. A garment can fail several types. Equal-length declarations failed on 313 designs, gathers on 124 and ease on 45. These failures describe disagreement with stored geometry. They do not establish that a declaration is wrong.

On screened-in designs Program gains 23 T2 passes and loses 11 against equality. Among the excluded designs it gains 8 and loses 14. Against the trained lookup the corresponding counts are 10 and 10, then 9 and 10. A favorable comparison with equality on consistent garments would overstate the evidence for generating the instructions. The lookup stays in the comparison.

The frozen 2,000-image reservation predates this analysis. Keep all 2,000 in the proposal comparison and report the older harvest screen separately as a sensitivity analysis. This explicitly deviates from the exclusion in the statistics template. Applying that exclusion to the primary sample and still claiming 2,000 pairs would require a different reservation. Do not replace designs or use the screen as a model input.

```bash
python -B scripts/audit_harvest_eligibility.py "$Shards" "$Validation" "$Lookup" | cmp - reports/paired8_eligibility.csv
```

## Panel assignment sensitivity on development images

The [external calibration](external-fronts.md#when-correspondence-changes-a-score) raises a separate question for T2. If visually indistinguishable panels admit multiple minimum-cost assignments, a predicted join may inherit different independent declarations. We keep the initial drawings, emitted requests, equal and procedure controls and all projected coordinates fixed across assignments. Only the independent transfer changes. This exploratory analysis does not change the reserved endpoint.

The [enumeration](../scripts/bound_paired_assignments.py) uses the frozen 500 development inputs. Rejects retain zero. For a unique optimum it reuses the original score. With two to 64 minimum-cost assignments it checks the original outcome and every alternative, keeping edge matching within each pair fixed. Beyond 64, it provisionally allows both outcomes. The [second pass](../scripts/resolve_paired_assignments.py) tries to certify a constant outcome or supply a counterexample. Original score columns remain unchanged.

Each candidate assignment maps a predicted panel to one target or to an unmatched slot. With a fixed drawing, the transferred rule and checker grade for a seam depend only on the mapped panels at its ends. A failing seam prevents a pass. Any assignment that rescues the garment must change at least one of those two choices. We branch on which choice to forbid and solve the remaining minimum-cost assignment to prune infeasible branches. If all seams pass but none match, a rescue must change a panel involved in a seam.

To disprove a pass, we first test every feasible assignment of the two endpoints of each seam, checking one optimal completion per combination. A failure at that seam persists under all completions with those same endpoint choices. If no seam can fail, the remaining way to fail is to lose every reference match. We branch on the endpoints of a currently matched seam until we find an assignment with no matches or rule it out. We check the local grade against the complete T2 checker and stop on an unexplained discrepancy. The [search](../scripts/assignment_conflicts.py) allows up to 128 distinct assignment evaluations and 4,096 visited exclusion sets per drawing and policy. An exhausted budget remains unresolved, with bounds [0, 1]. A different feasible tie resolution for each arm defines a sensitivity bound. No outcome is selected to replace the original grade.

Run the enumeration before the second pass using the unfiltered 8B validation records, reference file and the original sealed address projections and scores. The first eight inputs run before all 500. Use fresh private output paths.

```bash
for flag in --first ""; do
    python -B scripts/bound_paired_assignments.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Prior" ${flag}
    python -B scripts/resolve_paired_assignments.py "$Validation" "$Refs" "$Draw" "$Prior" "$Resolved" ${flag}
done
python -B -m pytest -q -p no:cacheprovider tests/test_assignment_{envelope,conflicts}.py
```

### Common order changes on the same 500 drawings

The [first pass](../reports/paired8_assignment_enumeration.csv) exceeded 64 alternatives on 71 Geometry drawings and 70 Program drawings. The [second pass](../reports/paired8_assignment_resolved.csv) certified a fixed outcome on 66 of these for each method. It left five or four unresolved, respectively, at the search budget. The resulting conservative T2 ranges are 74–82 for raw Geometry, 95–104 for equality, 102–111 for the procedure lookup and 104–109 for Program. The ranges allow each method its own extremes. They do not describe the difference under a shared rule.

We therefore [replayed panel order](../scripts/reorder_paired_assignments.py) under a common schedule. We changed the row order, the column order or both in the initial assignment matrix, then applied 16 seeded permutations of both axes. Each seed depends on the input rank, schedule and axis, with no method or score information. Cases whose bounds coincide retain their certified scores. We recompute transfer and checker outcomes for the other cases, sharing each initial assignment across the three Geometry policies. We check optimal cost within 1e-8 mm and keep the within-panel edge matcher fixed throughout.

| Assignment order | Raw | Equal | Procedure | Program |
| --- | ---: | ---: | ---: | ---: |
| Original | 80 | 102 | 109 | 108 |
| Reverse predicted panels | 75 | 96 | 103 | 104 |
| Reverse reference panels | 74 | 95 | 102 | 104 |
| Reverse both | 80 | 102 | 109 | 108 |

Across [all 20 schedules](../reports/paired8_assignment_orders.csv), Program exceeded Procedure in 11, tied in five and trailed in four. These are repeated evaluations of the same inputs. The changes do not provide 20 independent replications or a reason to choose a new evaluation order. The comparison with raw Geometry stayed positive even at the conservative extremes (104 versus 82). There is no stable lead over the lookup. We keep the registered T2 rule and prioritize complete recovery of the intended joins.

```bash
for flag in --first ""; do
    python -B scripts/reorder_paired_assignments.py "$Validation" "$Refs" "$Draw" "$Prior" "$Resolved" "$Orders" ${flag}
done
cmp "$Prior/all/bounds.csv" reports/paired8_assignment_enumeration.csv
cmp "$Resolved/all/bounds.csv" reports/paired8_assignment_resolved.csv
cmp "$Orders/all/orders.csv" reports/paired8_assignment_orders.csv
python -B -m pytest -q -p no:cacheprovider tests/test_reorder_paired_assignments.py tests/test_paired8_assignment_tables.py
```
