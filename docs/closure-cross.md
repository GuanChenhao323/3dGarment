# When do generated seam programs change the shape?

[Equal and Separate](geometry-controls.md) both intervene twice. They couple edge lengths before closing each panel and request seam operations again during the final projection. The [common-start projection](common-start.md) uses an independent panel closure. The difference between those experiments cannot isolate the effect of either stage.

## Exchange the final instructions

Keep the original 500 images, raw vectors, predicted actions and stitch addresses fixed. Cross the two closed drawings with the two final rule sets using [only prediction archives](../scripts/cross_closure_rules.py). The first letter denotes the closure, the second the final projection. E denotes equality, S the image-conditioned Separate rules. EE and SS are the archived cells. ES and SE exchange the last step. On a given closure, only the requested operations change. The solver targets 2.99 mm for equality and zero for gathers, and keeps each vertex within a 10 mm L1 ball around its own closed position. This last restriction does not constrain the preceding closure.

The [independent grader](../scripts/grade_closure_rules.py) rematches each start to the reference. At that start it applies the same mapping to each policy and rematches each successful result after solving. We retain rejections. Compare ES with EE and SS with SE to test changing only the last step. SE versus EE and SS versus ES test changing the closure. The interaction is SS − SE − ES + EE. The two trajectories do not share a common displacement center. For code validation we replay the original cells on the pilot and compare the complete grading path through case nine. The remaining original cells reuse final verdicts after checking all initial-map scores.

The two diagnostic cells ED and SD use the corresponding independent declarations on matched addresses and equality for every unmatched output. Only the grader can construct them. With complete correspondence we also minimize the maximum displacement radius required by all directed length inequalities at a 3 mm tolerance. This linear model preserves the shape of sewn edges up to positive scale and allows free straight edges to turn. It includes motion limits on curve support. The bound is specific to these degrees of freedom. A feasible solution need not pass cutting or rematching. A cut failure of one witness does not exclude other feasible solutions.

## Whole designs and the final rule set

[All 500 designs](../reports/closure_cross_closure.csv) include the same 15 generation rejections. T2 tests all generated seams and defaults to equality on unmatched ones. Verification additionally requires complete matching, directional agreement, cutting and stable rematching. The last two rows use privileged information.

| Start and projection | Verified | Exact and verified | T2 | IoU | Pair F1 | Unseen verified / 111 |
|---|---:|---:|---:|---:|---:|---:|
| EE | 92 | 56 | 242 | .688468 | .713441 | 4 |
| ES | 110 | 77 | 179 | .693706 | .709004 | 4 |
| SE | 87 | 54 | 150 | .699875 | .711892 | 4 |
| SS | 111 | 78 | 179 | .701204 | .712701 | 4 |
| ED | 120 | 84 | 293 | .691579 | .710118 | 4 |
| SD | 137 | 99 | 219 | .700556 | .712765 | 4 |

The [paired comparison](../reports/closure_cross_contrasts.csv) isolates projection at a fixed start. From E, substituting S at projection gains 24 verifications and loses six. From S it gains 25 and loses one. Changing the start with S projection adds only one verification and loses none. The T2 effect of S projection changes sign, from −63 at E to +29 at S. The verification gain does not generalize to the T2 endpoint. With declarations at projection, the two starts gain another 10 and 26 verifications respectively over predicted projection, with no losses.

Each start has 183 complete correspondences, 176 in common. In the [linear feasibility check](../reports/closure_cross_capacity.csv), 124 E and 143 S starts admit a solution within 10 mm, with 117 designs feasible under both. On unseen topologies only four starts per policy even have complete matches. All four verify already. Substituting reference declarations at projection cannot recover missing pairs.

## Which T2 checks change?

A [replay of the checker](../scripts/replay_cross_checks.py) partitions failed designs by whether a failed seam has an independent match. We set aside rejections and designs with zero matched stitches. The remaining failure categories are exclusive. A default is an unmatched generated stitch scored as plain. The reference gives no instruction for that address.

| Policy | Rejected | No matches | Pass | Defaults only | References only | Both |
|---|---:|---:|---:|---:|---:|---:|
| EE | 15 | 5 | 242 | 3 | 226 | 9 |
| ES | 15 | 5 | 179 | 79 | 99 | 123 |
| SE | 15 | 4 | 150 | 64 | 137 | 130 |
| SS | 15 | 4 | 179 | 68 | 101 | 133 |
| ED | 15 | 5 | 293 | 3 | 173 | 11 |
| SD | 15 | 4 | 219 | 96 | 66 | 100 |

At the same E start, all 33 T2 gains under S projection correct at least one frequent-ratio gather. Of 96 losses, 73 fail only on unmatched defaults, nine only on matched references and 14 on both. In these losses 492 of 493 failing defaults are at predicted gathers. Matched failures consist of 19 plain and 33 ease seams, including 18 and 31 at predicted gathers respectively. At the S start only four passes are lost, three on defaults alone. The [partition](../reports/closure_check_states.csv) and [paired failures](../reports/closure_check_changes.csv) retain the original metric. Neither a pass on an unmatched default nor a failure identifies the intended operation.

The [interval study](interval-program.md) tests competing directed ease and gather requests at the E start. Even perfect classification on matched edges need not resolve failures at unmatched edges.

## Fixed reference addresses

[Freeze the Prior map](../scripts/audit_closure_anchors.py) to compare residuals on exactly 8,983 matched seams in 477 designs including partial matches. This map differs from the independently rematched whole-design scores. Before projection, 1,123 E and 997 S seams exceed tolerance. The [final counts](../reports/closure_anchor_moves.csv) are EE 1,095, ES 1,078, SE 1,154 and SS 978. S projection fixes 147 and harms 130 from E, versus 236 and 60 from S, an interaction of −159 errors.

Comparing EE to SS fixes four plain seams, 117 frequent-ratio gathers and 135 other gathers. It introduces 53 plain and 86 ease errors. For the 986 nonmodal gathers the error count drops from 973 to 838, improving 55 designs and worsening none. Of the 148 passing residuals, 142 also have the correct donor. In the unseen subset, 30 of 239 nonmodal matches improve and none regress.

[Instruction attribution](../reports/closure_roles.csv) places all 139 harms at the requested gather itself, already outside tolerance after S closure. Of 141 gather requests on reference plain or ease seams, 139 regress. Local and Backoff both request the same donor in 45 of the regressions. Conversely, all 135 nonmodal fixes have the correct donor, including 79 where neither lookup selects it. Requiring lookup agreement would discard these requests.

[Check correspondence](../scripts/compare_closure_addresses.py) before interpreting this association. Of 8,983 anchors, [8,012 retain both ordered reference edges](../reports/closure_addresses.csv) at the two starts. They account for 101 harms (24 plain, 77 ease) and 110 nonmodal fixes. Restricting further to designs with complete correspondence at both starts leaves 26 harms (one plain, 25 ease) and 52 nonmodal fixes. All 19 stable unseen nonmodal fixes come from partial designs. These checks concern the two initial matches. They do not establish final correspondence or isolate a single intervention from coupled geometry changes.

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
run_both scripts/replay_cross_checks.py "$G/draw" "$F/draw" "$U/blind" "$U/grade" "$U/checks"
cmp reports/closure_check_states.csv "$U/checks/all/states.csv"
cmp reports/closure_check_changes.csv "$U/checks/all/changes.csv"
run_both scripts/audit_closure_anchors.py "$G/draw" "$F/draw" "$G/grade" "$H/grade" "$U/blind" "$U/anchor"
run_both scripts/attribute_closure_errors.py "$U/anchor" "$H/grade" "$F/draw" "$G/draw" "$C/draw" "$U/roles"
roots=("$H/grade" "$F/draw" "$F/grade" "$C/draw" "$C/grade" "$G/grade" "$G/draw")
run_both scripts/compare_closure_addresses.py "$U/roles" "${roots[@]}" "$U/addresses"
run_both scripts/measure_closure_motion.py "$G/draw" "$F/draw" "$G/grade" "$H/draw" "$U/motion"
run_both scripts/audit_closure_gains.py "$PAIR" "$REF" "$U/motion" "$G/grade" "$C/grade" "$Z/grade" "$Z/draw" "$U/audit"
for k in closure contrasts capacity; do
    cmp "reports/closure_cross_$k.csv" "$U/grade/all/$k.csv"
done
cmp reports/closure_anchor_moves.csv "$U/anchor/all/moves.csv"
cmp reports/closure_roles.csv "$U/roles/all/composition.csv"
cmp reports/closure_addresses.csv "$U/addresses/all/composition.csv"
cmp reports/closure_motion.csv "$U/motion/all/moves.csv"
cmp reports/closure_concentration.csv "$U/audit/all/moves.csv"
cmp reports/connected_fallback.csv "$U/audit/all/composition.csv"
python -B scripts/plot_closure_tradeoff.py
```
