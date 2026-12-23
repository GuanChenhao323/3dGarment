# Placement resolves many panel assignments in a reference diagnostic

The [frozen diagnostic](panel-pose.md) changes the matching cost on the same drawings. Placement on **both** sides is visible. The primary count is complete directed stitching after the ordinary edge matcher. The [table](../reports/panel_pose.csv) keeps 500 designs per generator, including 26 and 32 rejections.

| Cost | Geometry | Program | Geometry gains / losses | Program gains / losses |
|---|---:|---:|---:|---:|
| Shape | 141 | 126 | 0 / 0 | 0 / 0 |
| Center | 172 | 160 | 31 / 0 | 35 / 1 |
| Normal | 140 | 126 | 0 / 1 | 0 / 0 |
| Pose | 172 | 161 | 31 / 0 | 35 / 0 |
| Shift | 38 | 34 | 9 / 112 | 11 / 103 |
| Name | 171 | 159 | 30 / 0 | 33 / 0 |

Pose restored a feasible panel map in all 34 and 40 blocked outputs and a complete directed correspondence in 31 and 35. Of 111 unfamiliar contours per generator, only one Program output became complete under Pose. There is little evidence of extrapolation. The Name result suggests a strong slot prior in this distribution. The gains concern attribution in a paired evaluation. They do not imply that the drawn coordinates or seam lengths improved.

The [least-cost signed maps](../reports/panel_pose_witness.csv) cost at most 2 mm extra in total in 14 and 19 cases. Only one was tied. A single transposition sufficed in 21 and 21. Over 107 and 139 changed assignments the new reference center was closer in 99 and 132, and the normal in zero for both. Only 3 and 8 pairs of competing reference outlines were identical. In an additional tally comparing the generated panels exchanged by these permutations, 202 of 246 had the same rotation, 180 had equal vertex counts and 126 had identical edge-type sequences. Counts pool paired outputs, so they are descriptive.

The placement test passes the decision rule. [S107](pose-prior.md) returns to the original shape-only assignment and tests whether training outlines and generated placement can improve the actual drawings.

Run `experiments/structure/panel_pose.py ROOT AUDIT PAIRED REFS VALIDATION` after S102 with the same arguments as [S102](free-competition-results.md). Use `--published` to reproduce the two tables and compare to the pinned files.
