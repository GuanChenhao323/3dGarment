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
