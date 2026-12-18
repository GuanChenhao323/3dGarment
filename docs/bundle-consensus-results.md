# Can another generated drawing tell us how much cloth to allocate?

We froze the [construction test](bundle-consensus.md) on 500 development images. An 8B adapter generated a separate panel layout, stitching and program from each image. We kept the primary Joint prediction's own partners and rough geometry. To select construction lengths we compared three predictions in millimetres on those same pairs. The third prediction was allowed only where the two generated local address systems agreed. For the rotation control we also required a second compatible source. Every unsupported group reverted to Separate.

## Coverage and the first screen

The selection rule had access to 3,828 of 8,179 panel pairs, including 2,078 multi-stitch pairs, across 409 images. Thirty-two auxiliary Program outputs were unavailable. Another 18 locally compatible groups lacked a rotation partner. The eligible pairs contained 5,049 of 10,138 independently matched stitches and only 450 of 1,274 matched gathers. All primary drawings were produced. The original Free assignment left 3,854 predicted and 4,128 reference stitches unmatched. Only 181 garments had complete correspondence.

| Source | Correct gather side | Also within 3 mm | Exclusions | Removed / added vs Separate | Above 3 mm | Complete without exclusions | Cut failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate | 963 | 283 | 407 | 0 / 0 | 1,251 | 146 | 83 |
| NoEase | 943 | 231 | 466 | 121 / 180 | 1,341 | 141 | 89 |
| Program | 976 | 292 | 392 | 30 / 15 | 1,241 | 146 | 83 |
| Single | 975 | 294 | 392 | 30 / 15 | 1,238 | 146 | 83 |
| Measured | 973 | 287 | 401 | 31 / 25 | 1,240 | 146 | 84 |
| Rotated | 974 | 289 | 399 | 32 / 24 | 1,243 | 145 | 83 |
| Geometry | 971 | 288 | 406 | 29 / 28 | 1,248 | 145 | 83 |

Amount recovery reapplies the predicted ratio to the reference receiving edge and tests the normalized residual. Exclusions use optimistic individual edge bounds under a 10 mm motion budget. They ignore coupling between vertices. Twenty images had fewer exclusions than Separate and twelve had more. The paired 95% bootstrap interval for the difference in exclusions per design was [−0.062, 0]. The intervals against Measured and Rotated both crossed zero. Whole-group and single-stitch selection disagreed at only 11 stitches, with equal exclusion counts in every design. The screen admitted Program for execution without establishing a grouping benefit.

[Transfer support](../reports/consensus_support.csv) · [Matched gathers](../reports/consensus_rules.csv) · [Changes](../reports/consensus_change.csv) · [Motion and cuts](../reports/consensus_screen.csv) · [Differences](../reports/consensus_delta.csv) · [Screen decision](../reports/consensus_gate.csv)

## Could the selector have chosen a correct local request?

The [address audit](../reports/consensus_audit.csv) uses the original Free match. At this point the construction policy treats ease and equality together, and tests gathers for the right side and amount. This relaxation is specific to the construction step. We count a choice as locally possible even when the other stitches in the same group require incompatible choices.

| Why the initially excluded seam is difficult | Excluded under Separate | Escaped exclusion |
|---|---:|---:|
| No eligible Program group | 263 | 0 |
| All three local requests incorrect | 105 | 14 |
| A correct local request available, chosen | 13 | 13 |
| A correct local request available, missed | 26 | 3 |
| **Total** | **407** | **30** |

Of the 483 changed requests, 302 lacked an independent match. Of the 181 matched changes, 26 corrected the local request, 14 lost it and 141 left its correctness unchanged. The extra source was uniquely correct at 42 eligible sites, and was selected correctly at only two of these. Fourteen of the 30 removals occurred even though all candidate instructions there were wrong. Twelve of the 15 newly excluded stitches were also in that category. A small change to an incorrect ratio can move the seam across a feasibility threshold. A movement bound therefore cannot certify recovery of the design instruction. These are associations on shared drawings, with possible effects from neighbouring seams.

## Independent verification

**Drop the extra prediction.** The [projection comparison](consensus-projection.md) restored Typed ease on non-gathers in all seven arms. Separate here therefore differs from the historical Separate row. Each initial drawing was independently matched to its target. We evaluated a zero step and a bounded step from this drawing, including a fresh geometric assignment after the step. No generation, relation or numerical solve failed. There were 588 new solves after reuse. Each step stayed within the 10 mm per-vertex L1 bound. The initial drawings themselves differed, with mean maximum displacement from Free of 26.542 mm for Separate and 27.069 mm for Program.

| Source | Initial complete | T2 after | Verified before → after | Full rule set | Joint before → after | Cut failures after | IoU after | Stitch F1 after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate | 184 | 179 | 111 → 115 | 93 | 88 → 90 | 80 | .740997 | .769222 |
| NoEase | 181 | 178 | 111 → 114 | 94 | 89 → 91 | 85 | .740079 | .775348 |
| Program | 188 | 177 | 110 → 113 | 93 | 88 → 90 | 80 | .741463 | .766458 |
| Single | 188 | 177 | 110 → 113 | 93 | 88 → 90 | 80 | .741459 | .766458 |
| Measured | 185 | 176 | 111 → 115 | 93 | 88 → 90 | 81 | .741849 | .768392 |
| Rotated | 185 | 177 | 110 → 114 | 93 | 88 → 90 | 80 | .741334 | .768061 |
| Geometry | 180 | 178 | 111 → 115 | 93 | 88 → 90 | 82 | .741605 | .766839 |

The 90 joint successes were identical between Program and Separate, Single, Measured, Rotated and Geometry. Against NoEase, Program gained two and lost three (−0.2 percentage points, paired 95% interval −1.0 to +0.6). The independent check verified 113 Program garments even though 474 met their own requests. Against Separate, mean panel IoU rose by .000466 [+.000081, +.000883] and stitch F1 fell by .002764 [−.006650, +.001220]. Against NoEase, stitch F1 fell by .008890 [−.017002, −.001169]. Both point losses exceeded the .002 tolerance. These intervals describe the development population after multiple exploratory studies.

### Where the apparent advantage went

All 30 removed exclusions occurred on garments for which Separate lacked a complete initial assignment. Program also lacked one for 25 of those seam events. No garment with a removal passed verification in either arm. Conversely, neither verification loss was flagged by a new exclusion. The two lost garments kept their complete assignments and passed cutting and their own requests. Program introduced three gathers where the reference allowed ease. Those exact three stitches violated the independent 3 mm test after projection. Neither garment recovered every instruction under Separate either, so the two verification losses left joint success unchanged.

This comparison rules out adopting this particular selector. It leaves open how to generate instructions at unsupported addresses. It uses additional inference and cannot establish the effect of learning a program at fixed model cost. It also does not alter the [reserved single-generator comparison](reserved-e1.md).

[Pre and post scores](../reports/consensus_verified.csv) · [Paired changes](../reports/consensus_comparison.csv) · [Within-arm changes](../reports/consensus_transitions.csv) · [Decision](../reports/consensus_retention.csv) · [Screen to verification](../reports/consensus_bridge.csv) · [Verification losses](../reports/consensus_losses.csv)

## Reproduction

Use the [original timing archives](typed-construction-replay.md) plus the [site screen](site-choice-results.md) and the paired development predictions. Set the private input paths and run from the repository root. The secondary validation directory contains the frozen development generator outputs. Keep `PYTHONPATH` set to the repository, scripts directory and GarmentCode. Use the original deterministic CPU environment. Run both stages of each command before proceeding to the next.

```bash
twice() {
    nice -n 19 "$py" -B "$@" --first && nice -n 19 "$py" -B "$@"
}
twice scripts/construct_bundle_consensus.py "$features" "$data" "$serial" "$plain" "$validation" "$paired" "$star"
twice scripts/grade_bundle_consensus.py "$star" "$paired" "$refs"
twice scripts/execute_bundle_consensus.py "$star"
twice scripts/verify_bundle_consensus.py "$star" "$paired" "$refs"
twice scripts/audit_bundle_consensus.py "$star" "$paired" "$refs"
twice scripts/bridge_bundle_consensus.py "$star"
```

For an existing archive run the grade, verify, audit and bridge commands with `--published` instead of `twice` to reconstruct the tables and compare both copies. The [dated record](../reports/daily/2026-12-18.md) lists individual completion hashes. The 16-case subset has ranks 1–8 and 113–120. Every full run checks that its corresponding rows reproduce exactly.
