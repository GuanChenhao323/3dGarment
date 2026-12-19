# Image contrasts within a panel set did not improve selection

[Decision rule](within-roster.md) · [Blind selection](../scripts/select_within_roster.py) · [Independent grading](../scripts/grade_within_roster.py) · [Availability check](cover-instructions.md)

## Autonomous choices

On 500 development images, replacing the original structural score with a regression trained on differences within identical panel sets corrected 17 sewing graphs and broke 32. The paired change was −3.0 percentage points (95% design bootstrap interval −5.8 to −0.2). On the 42 unfamiliar graphs it corrected three and broke three. We stopped integration.

The 10,000 training images spanned 834 named panel sets, 342 represented once. Of these sets, 438 had multiple stitch-count vectors, covering 9,270 images. Only 152 of 459 pair-count indicators varied within a set. The within-set permutation changed 5,870 training labels and preserved every set's distribution of joint counts. The ridge penalty was 6,030.898. The image inputs were identical across fits. At test time 17 of the 500 generated sets had no exact training counterpart, including seven of the 42. These cases used all nearest training rows by panel-set symmetric difference.

| Choice from Open lists | Changed plans | Graph / 500 | Oriented / 500 | Signed contour / 500 | Instructions / 500 | Graph / 42 | Instructions / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 318 | 305 | 184 | 111 | 4 | 0 |
| Nearest panel-set mean | 127 | 269 | 254 | 157 | 95 | 3 | 0 |
| Shuffled within sets | 138 | 262 | 248 | 153 | 92 | 3 | 0 |
| Pooled image slope | 87 | 306 | 291 | 177 | 110 | 5 | 1 |
| Within-set image slope | 90 | 303 | 288 | 172 | 109 | 4 | 1 |

[All strata](../reports/within_scores.csv) · [Paired changes](../reports/within_effects.csv). The learned slope improved over the shuffled fit but did not surpass pooled regression with the same local intercept. All 500 inputs produced structurally valid programs in every arm. Within gained three and lost five complete ordered programs relative to Original. All arms use the same frozen planner for the menus and operation prediction. Even the mean-only control receives image-dependent candidates.

## Supplied alternatives

After sealing choices we asked whether each score favored the correct named counts over the original error, including targets beyond the menu. This conditions on original failure and correct panel names. A win only requires beating that single competitor.

| Conditional comparison | Errors | Prior wins | Shuffle wins | Pooled wins | Within wins | Within selected target |
|---|---:|---:|---:|---:|---:|---:|
| All named errors with correct panels | 85 | 30 | 32 | 25 | 27 | 14 |
| Target in list | 47 | 15 | 16 | 16 | 17 | 14 |
| Target missing | 38 | 15 | 16 | 9 | 10 | 0 |
| Unfamiliar graph and wrong stitch total | 16 | 5 | 6 | 4 | 4 | 1 |

Of the 16, one Within win was in the list and three were missing. Within lost one prior win and added none, failing the second gate. Only two of the 16 had no training example with exactly these panels. The scores cannot establish that the images lack information. The frozen descriptors, linear readout and selection on errors all limit interpretation. [All diagnostics including ties](../reports/within_contrasts.csv).

## How many correct programs could a selector ever recover here?

![Cumulative structural and instruction checks on these lists](../paper/cover_programs.svg)

The [diagnostic](cover-instructions.md) checks 39,690 archived plans, rejecting incompatible panel or stitch totals before matching. The learned and modal readers receive the same plan. The modal reader takes the most common training operation vector for each selected bundle. Amounts use the corresponding training medians in both. Each cell counts designs with a witness for that metric. A perfect selector can use reference answers to choose a different witness for each metric. Only the original row in each group corresponds to a single autonomous selection.

| Population and bank | Plans | Graph | Oriented | All predicted types | Predicted instructions | Modal instructions | Both readers, same plan | Predicted instructions with full boundary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 original | 500 | 318 | 305 | 207 | 111 | 106 | 104 | 71 |
| 500 one per named graph | 2,697 | 368 | 350 | 224 | 121 | 111 | 109 | 78 |
| 500 all | 39,690 | 368 | 364 | 266 | 139 | 124 | 119 | 126 |
| 42 original | 42 | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| 42 one per named graph | 213 | 11 | 10 | 1 | 1 | 0 | 0 | 0 |
| 42 all | 3,480 | 11 | 10 | 1 | 1 | 0 | 0 | 0 |

[Full checks](../reports/cover_instructions.csv). Ordered success requires a common mapping of sewn edges preserving cyclic order, partners, flips, kinds, donor sides and amounts at a 3 mm tolerance on the reference receiver. The final column also preserves free edge subdivisions in that same mapping. Neither matching test measures coordinates. On all 500, 121 designs had some success for both readers, but only 119 had a common successful plan. On the 111 with unfamiliar signed contours the learned reader reached seven ordered programs and two with full boundary preservation.

Only one of the 3,480 plans on unfamiliar graphs passed the ordered program check. Both image regressions chose this same plan. On its 14 panels and 53 seams, the prediction replaced two modal ease assignments with equality. Both readers marked two gathers. The predicted program passed even with panel names fixed, then failed when the free subdivisions were retained. In the subset of 16 wrong totals, five lists contained an oriented match and none had a witness with all operation types correct. These are limitations of the archived lists and readers. A different generator or operation predictor could change the ceiling.

**Decision.** Retire this candidate bank for improving novel coverage. The increase from 121 to 139 on all images cannot be extrapolated to unfamiliar graphs, where both ceilings are one. We return to comparisons of executable relations on independently generated drawings. The frozen main evaluation stays separate.

## Reproduction

Use the [Typed setup](typed-links-results.md#replay) and existing [Open menus and independent grades](cover-vote-results.md#reproduction). Run the first block only for a new study. It starts each stage on ranks 1–8 and 113–120 before all 500. All scores and individual drawings remain on the research server.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/select_within_roster.py "${d[@]}" "$star" "$paired"
twice scripts/grade_within_roster.py "$star" "$paired" "$refs"
twice scripts/audit_cover_instructions.py "${d[@]}" "$star" "$paired" "$refs"
```

For the sealed records, check the [daily log](../reports/daily/2026-12-20.md) and run the following on CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
cpu=(nice -n19 "$py" -B)
"${cpu[@]}" scripts/select_within_roster.py "${d[@]}" "$star" "$paired" --replay
"${cpu[@]}" scripts/grade_within_roster.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/audit_cover_instructions.py "${d[@]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/check_cover_witness.py "$star"
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_within_roster.py tests/test_cover_instruction_reports.py
```

Use `python -B scripts/plot_cover_programs.py` to reproduce the figure from aggregates.
