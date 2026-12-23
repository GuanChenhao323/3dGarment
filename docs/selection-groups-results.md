# Drawing selection depends on both execution and ties

[Protocol](selection-groups.md) · [Decision terms](../reports/selection_terms.csv) · [Grouped differences](../reports/selection_groups.csv) · [Original two-drawing comparison](choose-drawing-results.md)

Both drawings parsed for 452 inputs. Only Geometry parsed for 22, only Program for 16, and neither for ten. All 91 designs verified by at least one of the two original strategies are in the 452. Avoiding outright rejections therefore contributes **zero** extra verifications, although it can affect average fidelity. We retain all 500 inputs in the comparison.

## What selected the winner?

Each row below counts the first term that broke the tie among the 30 images on which exactly one of the two fixed outputs verified. We keep execution fixed to Procedure for Geometry and Emitted for Program. The entries give correct choices over decisions reached. The term that decides a comparison may differ across selectors.

| Term | Mixed | Lookup | Equal |
|---|---:|---:|---:|
| Fraction of own requests still violated | 11/11 | 11/11 | 10/12 |
| Initial mean excess | 8/11 | 8/9 | 9/14 |
| Maximum motion | 0 decisions | 0 decisions | 0 decisions |
| Default to Geometry | 7/8 | 7/10 | 3/4 |
| Overall | 26/30 | 26/30 | 22/30 |

For Mixed selection 282 images were decided by the remaining violation fraction. Only 11 of those had even one verified option. Selecting correctly on all 11 discordant cases therefore does not make this fraction an absolute test of correctness. Of 83 ties 63 verified under Geometry and 57 under Program. The preset tie direction accounts for six verifications relative to the opposite direction. No tie changes were fitted. The point advantage of Mixed over Equal selection is four designs and the identity of tied cases differs.

## Sensitivity to repeated structures

With the original target group hashes and 10,000 bootstrap replicates, the 95% intervals for the Verified difference in percentage points are as follows. Each contrast uses Mixed execution.

| Mixed selection compared to | Difference | 325 contour groups | 262 sewn-order groups | Net wins after removing one sewn-order group |
|---|---:|---:|---:|---:|
| Always Geometry | +2.2 | [+0.93, +3.59] | [0.00, +4.80] | 6 to 12 |
| Always Program | +2.2 | [+0.55, +4.09] | [+0.44, +4.09] | 7 to 12 |
| Lookup | 0.0 | [−0.60, +0.58] | [0.00, 0.00] | 0 |
| Equal | +0.8 | [−0.18, +1.73] | [0.00, +1.64] | 2 to 4 |

The gain and loss against Lookup fall in the same sewn-order group. Their effects cancel on every resample of those whole groups. This is not an equivalence test. Five of the 11 net gains over fixed Geometry come from a single sewn-order group. The grouped estimates limit the case for generalization and leave no clear advantage for choosing by emitted relations instead of retrieval.

Run `experiments/structure/selection_groups.py ROOT --published` with the [S108 archive](choose-drawing-results.md#reproduction) and the [original grouped records](grouped-generation.md). Omit the flag on fresh output. The program validates older rows through their per-file hashes and parent receipt because those rows predate the per-row source field.
