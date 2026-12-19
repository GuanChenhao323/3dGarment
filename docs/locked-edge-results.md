# Editing one side of a generated stitch

[Protocol](locked-edge-response.md) · [Coordinate edits](../scripts/locked_edge_response.py) · [Independent grade](../scripts/grade_locked_edges.py) · [Failure paths](../scripts/locked_response_paths.py)

## Intervention

We used two independently generated drawings per image from the [matched comparison](symmetric-execution-results.md). On Program, Model means the roles emitted with that drawing. On Geometry it means a separate continuation by the Program adapter given the image and Geometry's drawing. The second comparison costs an additional pass. Each source has its own training lookup and generated stitch addresses. Both readers use the same Contour estimator for directed amounts. Each edit starts from the raw drawing, before projection.

We intervened on every stitch where operation type or donor differed, chosen without reference access. For each stitch we changed either edge by +6 or −6 mm, one at a time, then pinned both endpoints of that edge. The peer edge can respond under the same 10 mm L1 limit per vertex. Hold leaves it as affected by the pinned edit. Equal sets a target of equal length. Ratio preserves the initial ratio. The two readers request equality, a prescribed gather ratio or the closest length inside the ease interval. With donor length d and receiver length r, that interval is r ≤ d ≤ (1 + allowance) r. The edited side may be either one. A request to shorten the receiver can require a different response from lengthening it.

Free endpoints slide along the chord. Bézier controls and vertices incident to circular arcs stay fixed. Curve lengths are remeasured after each step. The scalar search uses a bracketed root and 17 samples if the end of the displacement range does not bracket a solution. Consequently a blocked edit indicates failure of this local procedure. It cannot certify infeasibility under arbitrary vertex changes.

## Evaluation

We reconstructed the archived initial transfer and checked the independent directed residual at the original address. Each selected stitch contributes four interventions, including failures. The primary population requires an initial match passing the 3 mm test. A success requires the pinned edit to within 0.001 mm, the target still within 3 mm, no other initially passing matched stitch becoming invalid and no cutting failure on any panel. A solver stopped at a motion limit can still meet these criteria. Prior errors elsewhere need not be fixed. This is a local response test, with no claim of complete garment verification or drape quality.

The main summaries average fractions within designs first. Confidence intervals resample contributing designs with replacement in 10,000 paired draws using seed 1212. The supplementary 500-input mean counts designs with no eligible intervention as zero. Eligibility itself depends on each generated drawing and the two readers. It is inappropriate to pool the sources or treat the four directions as independent trials.

## What was edited?

| Drawing | Inputs | Rejected | Disagreements | Matched | Initially passing | Designs contributing to primary comparison |
|---|---:|---:|---:|---:|---:|---:|
| Program | 500 | 32 | 1,589 | 572 | 226 | 73 |
| Geometry | 500 | 26 | 1,535 | 613 | 244 | 70 |

The matched disagreements came from 138 and 137 designs respectively. There were 1,017 and 922 disagreements without a reference counterpart. We cannot assign them a reference operation. Both sources happened to generate 12,452 stitches each across accepted inputs. This is the stitch count in the `n` column of [the inventory](../reports/locked_inventory.csv), independent of the 500-image denominator. Across the matched disagreements we checked 23,700 method responses including 3,395 blocked attempts. The [second implementation](../scripts/verify_locked_response.py) used the reference stitch addresses and donor labels directly. It confirmed the target and collateral counts for 20,305 realized responses and checked cutting against the full checker for 50 Program and 46 Geometry outcomes.

## Primary results

| Response | Program successes / 904 | Mean over 73 designs | Geometry successes / 976 | Mean over 70 designs |
|---|---:|---:|---:|---:|
| Hold | 120 | 9.65% | 121 | 9.95% |
| Equal | 481 | 62.59% | 501 | 61.34% |
| Ratio | 519 | 71.96% | 537 | 68.78% |
| Lookup | 405 | 51.51% | 470 | 54.53% |
| Model | 274 | 39.96% | 249 | 37.01% |

[Attempt totals](../reports/locked_scores.csv) · [Paired estimates](../reports/locked_pairs.csv) · [Exclusive first failures](../reports/locked_paths.csv)

For Program, Model gained 100 attempts and lost 231 against Lookup. Its mean paired difference was −11.55 percentage points (95% interval −24.43 to +1.10) and −32.00 against Ratio (−42.08 to −22.19). For Geometry the difference against Lookup was −17.52 points (−30.02 to −4.90). With zero contribution from designs outside the primary comparison, the Model and Lookup means across all 500 were 5.83% and 7.52% for Program, 5.18% and 7.63% for Geometry. Neither comparison passed the decision rule.

Of the 904 Program interventions, 201 were blocked in each arm. With Model, the target missed on 375 more. Of those misses, 135 stopped short of their own response and 240 reached the requested length but failed the reference. Of 328 hits, 43 broke at least one previously passing neighbor and a further 11 failed cutting. The gap was already present on the edited seam. Across all outcomes including target misses, Model damaged neighbors in 105 attempts versus 121 for Lookup. For lengthening and shortening respectively, Model succeeded in 164 and 110 of 452 attempts, Lookup in 215 and 190. Original references were never used to choose the edited side.

## Preservation and correction behave differently

![Local success under the original and adaptive responses](../paper/locked_response.svg)

On an initially passing stitch, propagating the current ratio tends to retain a small residual by construction. For instance, if the target is an exact gather and current lengths are d and r, scaling both by a factor s scales the error |d / multiplier − r| by s. Keeping the ratio can perpetuate an existing error. It does not identify the operation.

| Original target | Seams | Correct type and side, Model / Lookup | Model success | Lookup | Ratio | Equal |
|---|---:|---:|---:|---:|---:|---:|
| Program passing | 226 | 45 / 160 | 39.96% | 51.51% | 71.96% | 62.59% |
| Program failing | 346 | 225 / 72 | 8.04% | 2.70% | 0.34% | 6.31% |
| Geometry passing | 244 | 46 / 177 | 37.01% | 54.53% | 68.78% | 61.34% |
| Geometry failing | 369 | 223 / 81 | 11.14% | 3.81% | 0.85% | 11.25% |

The failing stratum was separated after the primary comparison. These are distinct conditional populations. Correct role counts do not require the amount to be correct. Receiving a correct role also does not guarantee sufficient motion to execute it. The change of ranking cannot be turned into a selector by providing the initial reference status at inference.

## A test using only generated information

The [follow-up](response-preservation.md) kept Ratio whenever at least one predicted or lookup operation already passed at the raw lengths, then applied Model, Lookup or Equal elsewhere. Selection was sealed before joining the graded outcomes. On Program it chose preservation on 213 of 226 initially passing seams but also 144 of 346 initially failing ones. On Geometry the counts were 236 of 244 and 134 of 369.

| All matched disagreements | Program, 138 designs | Geometry, 137 designs |
|---|---:|---:|
| Model | 21.37% | 19.93% |
| Lookup | 23.36% | 22.39% |
| Ratio | 28.63% | 25.27% |
| Equal | 30.72% | 29.52% |
| Ratio or Lookup | 29.08% | 25.63% |
| Ratio or Equal | 30.19% | 28.78% |
| Ratio or Model | 30.54% | 28.91% |

The Program adaptive Model gained 9.17 points over Model (4.88 to 13.91). Against adaptive Lookup it gained 1.45 (−0.80 to 3.43), and against direct Equal it lost 0.18 (−1.27 to 0.98). The adaptive Model passed 561 edits versus 559 under Equal, yet had a slightly lower design average. It also harmed neighbors in 417 attempts versus 405 under adaptive Lookup. On Geometry it gained 3.27 points over adaptive Lookup (1.57 to 5.30), but was again below direct Equal. [Outcomes and branch counts](../reports/preserve_outcomes.csv) · [Paired effects](../reports/preserve_pairs.csv).

**Decision.** Do not integrate this policy. The method can recover some of the losses from replacing a usable ratio, but the model-specific gain is unresolved against equally routed controls. A useful next comparison must test correction of independently generated seams against Equal and measured proportions under the same budget, with reference status withheld. Selection on initially correct geometry alone would miss this failure mode.

## Reproduction

Use the private paths and single-thread environment of the [Contour experiment](contour-amount-results.md#reproduction-and-checks) and complete the [matched controls and continuation](symmetric-execution-results.md#reproduction) first. Only a new archive needs the creation steps. Each stage checks ranks 1–8 before all 500.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/locked_edge_response.py "$val" "$draw" "$out"
twice scripts/grade_locked_edges.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/choose_edit_preservation.py "$val" "$out"
twice scripts/grade_edit_preservation.py "$out"
```

For existing archives use the following commands. Replay regenerates the moves. Published mode checks the sealed per-design grades and recomputes the tables. The path analysis separately reconstructs the design rates from individual attempts.

```bash
export CUDA_VISIBLE_DEVICES=""
cpu=(nice -n19 "$py" -B)
"${cpu[@]}" scripts/locked_edge_response.py "$val" "$draw" "$out" --replay
"${cpu[@]}" scripts/grade_locked_edges.py "$val" "$refs" "$draw" "$look" "$out" --published
"${cpu[@]}" scripts/locked_response_paths.py "$out" | cmp - reports/locked_paths.csv
"${cpu[@]}" scripts/verify_locked_response.py "$val" "$refs" "$draw" "$look" "$out"
"${cpu[@]}" scripts/choose_edit_preservation.py "$val" "$out" --replay
"${cpu[@]}" scripts/grade_edit_preservation.py "$out" --published
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_locked_edge_response.py tests/test_symmetric_execution.py tests/test_continued_roles.py tests/test_locked_response_paths.py tests/test_edit_preservation.py
```

The [daily log](../reports/daily/2026-12-20.md) records code and archive identifiers. Coordinates, images and case records stay on the server. Only aggregate tables are published.
