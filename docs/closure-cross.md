# When do generated seam programs change the shape?

[Equal and Separate](geometry-controls.md) both intervene twice. They couple edge lengths before closing each panel and request seam operations again during the final projection. The [common-start projection](common-start.md) uses an independent panel closure. The difference between those experiments cannot isolate the effect of either stage.

## Exchange the final instructions

Keep the original 500 images, raw vectors, predicted actions and stitch addresses fixed. Cross the two closed drawings with the two final rule sets using [only prediction archives](../scripts/cross_closure_rules.py). The first letter denotes the closure, the second the final projection. E denotes equality, S the image-conditioned Separate rules. EE and SS are the archived cells. ES and SE exchange the last step. On a given closure, only the requested operations change. The solver targets 2.99 mm for equality and zero for gathers, and keeps each vertex within a 10 mm L1 ball around its own closed position. This last restriction does not constrain the preceding closure.

The [independent grader](../scripts/grade_closure_rules.py) rematches each start to the reference. At that start it applies the same mapping to each policy and rematches each successful result after solving. We retain rejections. Compare ES with EE and SS with SE to test changing only the last step. SE versus EE and SS versus ES test changing the closure. The interaction is SS − SE − ES + EE. The two trajectories do not share a common displacement center. For code validation we replay the original cells on the pilot and compare the complete grading path through case nine. The remaining original cells reuse final verdicts after checking all initial-map scores.

The two diagnostic cells ED and SD use the corresponding independent declarations on matched addresses and equality for every unmatched output. Only the grader can construct them. With complete correspondence we also minimize the maximum displacement radius required by all directed length inequalities at a 3 mm tolerance. This linear model preserves the shape of sewn edges up to positive scale and allows free straight edges to turn. It includes motion limits on curve support. The bound is specific to these degrees of freedom. A feasible solution need not pass cutting or rematching. A cut failure of one witness does not exclude other feasible solutions.

## Measuring the change in geometry

The [motion audit](../scripts/measure_closure_motion.py) compares corresponding panel vertices. Free denotes independent closure with the same underlying vectors. We report the largest per-vertex L1 change. For translation alignment, use the coordinates x + y and x − y. The L1 ball in the original coordinates becomes a square in these coordinates. Centering each panel's displacement ranges independently gives the exact minimum maximum L1 change under translations.

For any two vertices on a panel, rigid alignment preserves their distance. If both vertices move by at most r in Euclidean distance, their separation changes by at most 2r. Half the largest absolute change of separation therefore bounds the necessary maximum displacement from below, even allowing independent panel rotations and translations. We use fixed vertex correspondences. The bound concerns these two specific drawings. It says nothing about the smallest motion required by another viable pattern.

| Drawings compared | Median peak L1 (mm) | Peak over 10 mm | Over 10 after translation | Rigid lower bound over 10 |
|---|---:|---:|---:|---:|
| Free to Equal closure | 30.193 | 411 | 393 | 359 |
| Free to Separate closure | 21.022 | 384 | 364 | 319 |
| Equal to Separate closure | 29.924 | 289 | 289 | 289 |
| Equal closure to EE | 0.000 | 0 | 0 | 0 |
| Separate closure to SS | 0.067 | 0 | 0 | 0 |
| Free to EE | 30.193 | 411 | 393 | 360 |
| Free to SS | 21.059 | 384 | 364 | 322 |
| EE to SS | 30.213 | 289 | 289 | 289 |

All [motion statistics](../reports/closure_motion.csv) condition on the same 485 available drawings. Comparing the two final outputs, only one of 25 verification gains exceeded 10 mm in the raw frame. All six losses still exceeded 10 mm under the rigid lower bound. No difference in coordinates appeared among the 86 verified under both methods.

## A misleading improvement on the development set

An [exploratory audit](../scripts/audit_closure_gains.py) groups designs by exact reference graph, ignoring panel order, names and cyclic starting points. The 25 SS gains relative to EE span seven graphs. The largest accounts for 11. Excluding any one graph from the 500 leaves at least eight net gains. No net gain or individual win occurs on the 111 unseen targets.

After inspecting motion, we tried a whole-design switch. Use SS only if the two pre-projection drawings differ by at most 10 mm in maximum vertex L1 distance. Otherwise use EE. This rule uses predicted shapes at application time. Its choice was informed by the development outcomes.

| Selection | Verified / 500 | Gains / losses vs EE | T2 | Correct nonmodal gathers / 986 | Mean IoU |
|---|---:|---:|---:|---:|---:|
| EE | 92 | 0 / 0 | 242 | 0 | .688468 |
| SS | 111 | 25 / 6 | 179 | 142 | .701204 |
| Switch | 116 | 24 / 0 | 273 | 0 | .688512 |

The [same-address comparison](../reports/closure_concentration.csv) uses the original Prior matches. A nonmodal hit requires both the right donor and the correct directed geometry for a gather away from the frequent 1.1 ratio. The switch eliminates every one of these hits. It retains only 71 correct donors among matched gathers, down from 874. Its higher aggregate verification rate hides lost instructions. We keep the original methods and require local instruction checks alongside design-level verification.

![Rates and counts for six policies](../paper/closure_tradeoff.svg)

The [plot script](../scripts/plot_closure_tradeoff.py) reads only aggregate tables. Predicted denotes SS and Fixed ratio uses its donor predictions with the frequent ratio 1.1. Local and Backoff are training lookups. Motion switch is the post-hoc selection described above.

## Replay

Continue from the [geometry controls](geometry-controls.md#reproduction), the [structural lookup](structural-closure.md) in C and the [connected proposal experiment](connected-panels.md#replay) in Z. Choose a fresh directory U in the server home. The projection command reads only generated archives. The last command uses the grade of the original connected proposal comparison.

```bash
set -euo pipefail
run_both scripts/cross_closure_rules.py "$G/draw" "$F/draw" "$U/blind"
run_both scripts/grade_closure_rules.py "$PAIR" "$REF" "$G/draw" "$F/draw" "$G/grade" "$U/blind" "$U/grade"
run_both scripts/measure_closure_motion.py "$G/draw" "$F/draw" "$G/grade" "$H/draw" "$U/motion"
run_both scripts/audit_closure_gains.py "$PAIR" "$REF" "$U/motion" "$G/grade" "$C/grade" "$Z/grade" "$Z/draw" "$U/audit"
cmp reports/closure_motion.csv "$U/motion/all/moves.csv"
cmp reports/closure_concentration.csv "$U/audit/all/moves.csv"
cmp reports/connected_fallback.csv "$U/audit/all/composition.csv"
python -B scripts/plot_closure_tradeoff.py
```
