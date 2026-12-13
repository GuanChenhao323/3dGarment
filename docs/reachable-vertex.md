# Drawing within reach of a bounded solver

A correct graph can come with dimensions that the solver cannot reconcile. We diagnose this failure on the [factored sewing plans](port-stream.md) and change the training objective of the [paired vertex head](stitch-vertex.md).

## Privileged diagnostic

We consider all 236 of 500 generated designs whose directed sewing graph agrees after collapsing consecutive unstitched edges. For 142 exact matches we preserve every edge. For 94 additional cases we preserve the collapsed runs. For each connected component we enumerate all oriented correspondences, transfer reference declarations and use a component assignment to minimize the number of individually infeasible seams. We separately check for any assignment with a feasible shared-vertex solution. Sewn chords retain their direction and curve shape, while free straight edges can turn. The budget is 10 mm per point in L1 and the tolerance is 3 mm. Reference geometry and instructions enter only this diagnostic.

| Structural agreement | Designs | Blocked on individual seams | Blocked jointly | Feasible | Witness also passes cut |
|---|---:|---:|---:|---:|---:|
| Exact | 142 | 60 | 12 | 70 | 69 |
| Collapsed only | 94 | 36 | 8 | 50 | 50 |
| Combined | 236 | 96 | 20 | 120 | 119 |
| Unseen subset of combined | 10 | 7 | 2 | 1 | 1 |

In the [diagnostic table](../reports/port_stream_reach_236.csv), chosen feasibility uses minimum contour cost. The three clean columns evaluate existing drawings with those transferred instructions. They do not contribute to ordinary verification. Feasibility concerns the stated solver model. The cut column checks a particular minimum-radius witness, so its failure does not exclude other cuttable solutions.

The sole unseen exact match had 61 stitches. The ordinary geometry matcher assigned 52. The original drawing had 35 violations on these addresses and program projection reduced them to 21. Even granting a choice of all structurally consistent assignments, every assignment had at least 11 individually unreachable stitches. This separates assignment error from an obstacle in the drawing itself.

## Training objective

On the frozen prefix generator we change only the objective of the paired vertex head. Every head uses the same image, generated action history, neighboring edges and opposite endpoints. During training we use the original training actions and the frozen decoder's curve classes and control offsets. For a chord of L1 span D and curve length L, uniform scaling by s changes the chord by |s − 1|D. If both endpoints move by at most B in L1 then |s − 1|D ≤ 2B. The relaxed length interval is therefore [max(0, L − 2BL/D), L + 2BL/D]. Ignoring interior motion and shared vertices enlarges the feasible set. This bounds what can be corrected and cannot certify joint feasibility.

For ordered long-side interval [a₋, a₊] and short-side interval [b₋, b₊], use the maximum of zero and the following two terms before applying the 3 mm tolerance.

| Declaration | Long side too long | Short side too long |
|---|---|---|
| Equality | a₋ − b₊ | b₋ − a₊ |
| Ease with upper fraction e | a₋ / (1 + e) − b₊ | b₋ − a₊ |
| Gather with ratio r | a₋ / r − b₊ | b₋ − a₊ / r |

During training we evaluate lines and circular arcs analytically and Béziers with 12-point Gauss–Legendre quadrature. We floor D at 0.000001 mm and stop gradients through the interval half-width. The approximate quadrature and floor make this a training surrogate. The independent evaluator uses the existing curve implementation. We subtract 3 mm, clamp at zero, normalize by 120 mm, and add 0.25 times the mean smooth L1 penalty with transition 0.1 to the original position loss.

The paired control uses only position loss. Measured and program heads use B = 10 with the two training label sources. Direct uses the same program labels with B = 0 during training. All arms receive identical frozen predicted gather codes at inference, equality on all remaining stitches, and the same 10 mm solver allowance. We retain all failures. The fixed-address residual comparison uses only designs valid in every arm. Independent verification recomputes each drawing's initial assignments before projection and rematches afterward.

## Reproduction

Start with the [count](remaining-counts.md#reproduction), [vertex](stitch-vertex.md) and [factored](port-stream.md#reproduction) experiments. Set PORT to the private root of the factored study and R to a new private output directory. Use the vertex study arrays and its saved full results.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_port_reach.py "$PAIR" "$PORT/draw" "$PORT/score/full" "$v/pred/full" "$v/solve" "$R/reach" $flag
done
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  "${py[@]}" scripts/train_reachable_vertex.py "${train[@]}" "$R/fit/$part" "${flag[@]}"
  args=("${train[@]}" "$blind" "$v/fit/full" "$v/pred/full" "$v/solve" "$R/fit/$part" "$R/pred/$part")
  "${py[@]}" scripts/predict_reachable_vertex.py "${args[@]}" --first
  if [[ "$part" == full ]]; then "${py[@]}" scripts/predict_reachable_vertex.py "${args[@]}"; fi
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_reachable_vertex.py "$PAIR" "$REF" "$R/pred/full" "$v/pred/full" "$v/score/full" "$v/grade/full" "$R/grade" $flag
done
```

## Fixed correspondence diagnostic

Freeze the original paired head's correspondences across all heads. Seven designs have none. The 493 with at least one match contribute 8,748 addresses. The 153 initially complete designs contribute 2,620. Only this diagnostic conditions on coverage. It uses privileged reference rules and asks whether any solution exists under the geometry restrictions and 10 mm budget.

| Training | Feasible among 493 | Feasible among 153 | Cuttable witness among 153 | Individually blocked designs among 153 | Joint failures only among 153 |
|---|---:|---:|---:|---:|---:|
| Original paired head | 211 | 88 | 87 | 48 | 17 |
| Measured interval | 240 | 99 | 97 | 45 | 9 |
| Program interval | 249 | 100 | 97 | 40 | 13 |
| Program direct | 300 | 109 | 106 | 37 | 7 |

[Counts](../reports/vertex_feasibility_500.csv) and [paired contrasts](../reports/vertex_feasibility_paired_500.csv) show 21 gains and zero losses for direct supervision against the original head on complete designs. The observed increase is 13.73 percentage points (paired bootstrap interval 8.50 to 19.61). The particular LP witness can fail the cut check even if another solution passes it. Independent rematching and predicted rules are required to evaluate generated garments.

For two adjacent seam inequalities, combine coefficients at shared vertices and form a convex combination of the rows. For a combined inequality c + Σ wᵢ·uᵢ ≤ 0, a positive value of c − 10 Σ ‖wᵢ‖∞ certifies infeasibility under per-vertex L1 bounds. Evaluate endpoints and changes of the active absolute component. This certificate accounts for only one of the original 17 joint failures in the complete subset. Retain global panel constraints.

## Direct supervision control

Cross direct training on measured or program targets with equal, measured and program projection policies. Training uses zero slack for both direct objectives. At inference all policies share the same movement budget. Replay the original program drawing and projection before accepting a new case.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_vertex_feasibility.py "$R/pred/full" "$v/pred/full" "$v/score/full" "$R/diagnostic" $flag
done
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  "${py[@]}" scripts/direct_vertex_control.py train "${train[@]}" "$R/fit/$part" "$R/control/$part" "${flag[@]}"
done
for flag in --first ""; do
  "${py[@]}" scripts/direct_vertex_control.py predict "${train[@]}" "$blind" "$v/pred/full" "$R/fit/full" "$R/pred/full" "$R/control/full" "$R/control/pred" $flag
done
```

Score each drawing before projection and independently rematch the result of each policy. Compare training targets at each fixed policy, policies at each fixed training target, and the two end-to-end combinations. Count every input in the IoU and F1 means. Chamfer is conditional on valid drawings.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/grade_direct_control.py "$PAIR" "$REF" "$R/control/pred" "$R/pred/full" "$v/score/full" "$R/control/grade" $flag
done
```

## Interpreting a T2 pass

Use the [same five definitions of T2 and verification](intent-source-replay.md) on the initial and final geometry. The raw view delivers the drawing without rules. The unsolved view attaches the predicted gather program at exactly the same coordinates. Equality is the default at every other stitch. The two views must agree on independent outcomes. Projected views deliver the rules used for that projection. Reconstruct each projection from the saved step. Check every independently graded T2, strict T2 and verification bit again. Partition strict passes that fail verification by the first failure of cutting, directed length or stable rematching. Each case keeps all methods, including length-limit failures. A missing reference and an extra predicted stitch can occur together.

Use the original vertex study variables, with `$v/grade/full` pointing to the full rematch. The cell-feature runs rely only on previously sealed solutions and scores.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/replay_vertex_t2.py "$PAIR" "$REF" "$v/pred/full" "$v/score/full" "$v/solve" "$v/grade/full" "$R/control/pred" "$R/control/grade" "$R/control/replay" $flag
done
```

## Transfer to projected image features

Start from [the frozen vision experiments](frozen-vision.md) with `$root/projected/{pilot,full}` containing the prepared features, data and serial fits. Assign a fresh directory under the home folder to `Q`. Use the Python command array and thread limits from the original vertex study. Keep evaluation references outside training and generation.

The projected model takes the same number of input channels as the cell model. Feature extraction has additional cost. Train the position and two direct heads on the same frozen states. Verify every target and input tensor before fitting. Use the prefix-only action sequence without count hints. Save all drawings, policies and solver steps privately, including rejected designs. The pilot of the additional heads uses a subset of the full frozen model's training data. It checks two epochs on 128 designs and eight predictions. Both full evaluation and the eight-case checks define unseen structure against the 10,000-design training inventory.

```bash
set -e
f="$root/projected/full"
base=("$f/features" "$f/data" "$f/fit" "$Q/full/plain")
for part in pilot full; do
  src="$root/projected/$part"
  d="$Q/$part"
  mkdir -p "$d"
  "${py[@]}" scripts/train_serial_plain.py "$src/features" "$src/data" "$src/fit" "$d/plain"
  "${py[@]}" scripts/predict_serial_plain.py "$src/features" "$src/data" "$src/fit" "$d/plain" "$d/plain_pred"
  "${py[@]}" scripts/train_pair_readout.py "$src/features" "$src/data" "$src/fit" "$d/plain" "$d/relations"
done
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  d="$Q/$part"
  "${py[@]}" scripts/train_remaining_counts.py "${base[@]}" "$d/counts" "${flag[@]}"
  "${py[@]}" scripts/predict_remaining_counts.py "${base[@]}" "$Q/full/plain_pred" "$d/counts" "$d/decode"
done
args=("${base[@]}" "$Q/full/relations")
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  d="$Q/$part"
  "${py[@]}" scripts/transfer_vertex.py train "${args[@]}" "$d/vertex" "${flag[@]}"
  for check in --first ""; do
    if [[ "$part" == pilot && -z "$check" ]]; then break; fi
    "${py[@]}" scripts/transfer_vertex.py predict "${args[@]}" "$Q/full/plain_pred" "$Q/full/decode/blind" "$d/vertex" "$d/draw" $check
    "${py[@]}" scripts/grade_transfer_vertex.py "$PAIR" "$REF" "$d/draw" "$d/grade" $check
  done
done
```

The scores table counts exact graphs that survive each check. The overall verification column also includes geometrically consistent results on graphs with different subdivision. The summary and paired tables use the same definitions and contrasts for both image representations.

## Development outcomes with identical predicted rules

All four heads yielded 500 valid drawings. They share the prefix actions, the frozen predicted program policy and the 10 mm projection budget. The [summary](../reports/reachable_vertex_500.csv) measures excess over 3 mm at the original position head's 8,748 matched addresses before and after projection. Whole-garment outcomes use each head's independent correspondence. Strict T2 additionally requires complete initial correspondence. Verification also requires directed tolerances, the cutting checks and stable rematching.

| Training | Fixed violations before → after | Complete | T2 | Strict T2 | Verified | Exact and verified | Cut failure | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Position | 5,772 → 1,718 | 153 | 120 | 78 | 75 | 51 | 77 | .6975 | .6891 |
| Measured interval | 5,488 → 1,622 | 152 | 132 | 85 | 83 | 55 | 77 | .6968 | .6894 |
| Program interval | 5,589 → 1,564 | 153 | 131 | 83 | 81 | 54 | 74 | .6978 | .6894 |
| Program direct | 3,877 → 1,286 | 153 | 156 | 90 | 87 | 58 | 77 | .6968 | .6918 |

The [paired results](../reports/reachable_vertex_paired_500.csv) show 15 verification gains and three losses from position to program direct. The increase is 2.4 percentage points (95% design bootstrap interval 0.8 to 4.0). Of the 36 additional T2 passes on net, 24 are explained by the increase in incomplete passes from 42 to 66. The number of complete matches is unchanged, with eight gains and eight losses. The difference in mean IoU is −0.00069 (−0.00163 to 0.00024) and the F1 difference is +0.00274 (−0.00574 to 0.01127). Total cut failures remain 77 but 24 regressions offset 24 recoveries.

With program supervision held fixed, direct training gained nine verifications and lost three against the interval loss, a 1.2 point difference (−0.2 to 2.6). With interval training held fixed, program supervision gained four and lost six against measured supervision. These are exploratory comparisons at a single seed. They motivate a matched measured-direct control. Of the 111 designs whose topology was absent from training, only five had complete initial correspondence in each arm. The direct model verified two and the position control one. No exact graph verified on this subset.

### Which seams improved?

We [replayed the saved solutions](../reports/direct_transitions_500.csv) at the original 8,748 reference addresses on identical generated stitch paths. The table compares post-solve coordinates under the same frozen rule predictions. A recovery crosses from above 3 mm in the position control to within tolerance under direct training. A regression crosses the other way.

| Independent reference | Addresses | Position violations | Recovered | Regressed | Direct violations |
|---|---:|---:|---:|---:|---:|
| Equal | 7,157 | 793 | 524 | 126 | 395 |
| Ease | 602 | 144 | 38 | 7 | 113 |
| Gather | 989 | 781 | 31 | 28 | 778 |

Equality accounts for 398 of the 432 net recoveries. Gathers represent 989 of 8,748 addresses and 778 of 1,286 remaining errors. The frozen execution policy maps ease to equality, so a reduction on ease addresses can occur without correct classification. These seam counts are clustered by design.

In a post hoc diagnostic, 137 designs had the same complete correspondence at both initial drawings and retained every assignment after both projections. Verification rose from 74 to 84 on this subset, gaining 12 and losing two. Of those 12 gains, 11 eliminated all pre-existing fixed-address violations and one already had none. Of the 19 violations eliminated among the gains, 17 were equality errors. The two losses had no directed violations in either solution. This subset is selected on outcomes and is used only to inspect mechanism. The 500-input result remains the comparison.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_direct_transitions.py "$v/pred/full" "$v/score/full" "$v/solve" "$R/pred/full" "$R/grade" "$R/diagnostic" "$R/transitions" $flag
done
```

## Can a predicted rule and the intended gather both hold?

Use the program-direct head's own initial correspondences. They yield 986 matched reference gathers on 235 designs. The earlier figure of 989 used the position control's addresses. The [conflict table](../reports/gather_strips_500.csv) uses the same 986 for all three projection policies.

For a reference donor of length A and receiver of length B, a ratio r requires B between A/r − 3 and A/r + 3. For a reversed predicted gather of ratio s the bounds become s(A − 3) and s(A + 3). Equality centers the band at A with half-width 3. For each edge take the isolated length interval allowed by positive scaling, curve support and the 10 mm budget. Eliminate B by requiring every lower line to lie below every upper line at a common A in its interval. A nonempty intersection admits a pair of lengths in this relaxation. Panel closure or shared endpoints may still exclude it. We compared the test to 100 random linear programs.

| Policy | Above 3 mm | Reference infeasible | Predicted infeasible next | Separately possible but incompatible | Both compatible in isolation |
|---|---:|---:|---:|---:|---:|
| Equal | 933 | 218 | 255 | 428 | 32 |
| Measured | 799 | 218 | 37 | 380 | 164 |
| Program | 767 | 218 | 33 | 367 | 149 |

The four failure columns assign the first applicable category. In the program arm, 587 reference errors pass the predicted rule and 18 predicted errors pass the reference. Among the 367 conflicts, 115 requested equality, 10 reversed the donor and 242 predicted the correct side but an incompatible ratio. Of 320 matched gathers on 76 initially complete designs with gathers, 222 fail after program projection. These include 55 reference-infeasible cases, 11 prediction-infeasible cases, 110 conflicts and 46 compatible cases. Compared with equal projection the program arm recovers 185 reference gathers and regresses on 19 across all inputs. Over the 111 unseen designs the net gain is nine (15 recoveries, six regressions). These descriptive counts do not imply independent seam observations or guarantee improvements in entire garments.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_gather_strips.py "$v/pred/full" "$R/pred/full" "$R/control/pred" "$R/grade" "$R/strips" $flag
done
```

## Crossed development results for direct losses

Both coordinate heads trained for 18 epochs with 301,662 seam labels per epoch and produced 500 valid initial drawings. All solver outputs were valid. See [all six conditions](../reports/direct_control_500.csv) and their [paired comparisons](../reports/direct_control_paired_500.csv).

| Coordinate loss | Projection | T2 | Strict T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Measured | Equal | 144 | 73 | 70 | 40 | .6943 | .6863 |
| Measured | Measured | 148 | 84 | 82 | 52 | .6970 | .6868 |
| Measured | Program | 152 | 92 | 89 | 59 | .6962 | .6887 |
| Program | Equal | 143 | 71 | 67 | 38 | .6949 | .6857 |
| Program | Measured | 146 | 81 | 79 | 50 | .6975 | .6889 |
| Program | Program | 156 | 90 | 87 | 58 | .6968 | .6918 |

**Source of coordinate supervision.** At fixed program projection, replacing measured with declared training targets gained one verification and lost three. With equality or measured projection, the replacement gained none and lost three. The difference between the two coordinate heads is small and gives no evidence that program labels improve vertex prediction over this measured control.

**Source of predicted operations.** At fixed program-trained coordinates, program projection gained 21 and lost one against equality (+4.0 percentage points, 95% design bootstrap interval 2.4 to 5.8). Against measured projection, it gained ten and lost two (+1.6 points, 0.4 to 3.0). At fixed measured coordinates, program projection gained nine and lost two against measured projection (+1.4 points, 0.2 to 2.8). These two comparisons reuse the same actions and predicted operations. The reported intervals are exploratory and unadjusted.

**Combined systems.** Program training and projection together gained ten verifications and lost five against measured training and projection (+1.0 point, −0.4 to 2.6). The T2 difference was +1.6 points (−0.6 to 3.8). Mean differences were −0.00021 in IoU and +0.00498 in stitch F1. The two intervals include zero. All six combinations verified just two designs in the 111 unseen cases, with no exact graph verified. The three projections do not change the generated graph.

## Independent scoring on the same vertices

On all 500 inputs the [replay](../reports/vertex_t2_sources_500.csv) recovered every previously reported independent T2, strict T2 and verification result for every projected policy. With the program-direct head, delivering the unsolved program changed native T2 from four to seven passes. The drawing stayed fixed, independent T2 stayed at 12, and eight designs verified either way.

| Program-direct drawing | Native T2 | Transferred T2 | At least one match | Full coverage | Verified |
|---|---:|---:|---:|---:|---:|
| Raw | 4 | 12 | 12 | 9 | 8 |
| Unsolved program | 7 | 12 | 12 | 9 | 8 |
| Equal projection | 191 | 145 | 143 | 71 | 67 |
| Measured projection | 241 | 147 | 146 | 81 | 79 |
| Program projection | 246 | 158 | 156 | 90 | 87 |

At the final program coordinates, 92 designs passed only the delivered declarations and four passed only transferred checks. Of 158 transferred passes, two lacked a match and 66 had incomplete coverage. One further design failed cutting and two violated the directed tolerance. No additional design failed rematching at this stage.

The [paired comparisons](../reports/vertex_t2_sources_paired_500.csv) give 79 verification gains and no losses from executing the program on the same starting drawing. Replacing both the raw position control and its lack of projection with program-direct training and projection changes mean IoU by −0.00257 (95% bootstrap interval −0.00382 to −0.00134) and F1 by +0.00131 (−0.00658 to 0.00908). This changes two experimental factors. Use the equality and measured controls to isolate the benefit specific to executable rules.

## Is a variable magnitude necessary?

Keep the same program-direct drawings, role predictions and donor directions. Replace each predicted gather amount with 1.10, the unique training mode after rounding to five decimals, and recompute projection. The [outcome table](../reports/direct_gather_mode_500.csv) and [paired differences](../reports/direct_gather_mode_paired_500.csv) show that learned program magnitudes reduce seam errors from 1,329 to 1,263 and increase mean IoU by 0.00151 (0.00025 to 0.00282). They gain one verification and lose two (88 to 87). T2 drops from 159 to 156. With measured roles, the learned amounts verify 79 designs and the same constant verifies 85. The constant itself uses the program training labels.

The [stratified changes](../reports/direct_gather_mode_changes_500.csv) use independent initial matches. Ordinary denotes no matched reference gather. Modal requires at least one and every matched gather at 1.10. Other requires at least one different ratio. On partial matches these names describe only observed references. The program role predictor with a fixed amount improves verification over equality by 22 gains in the modal group and one loss in the ordinary group. Among the 53 complete designs with another ratio, only one verifies with the learned amount and none with the constant.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/direct_gather_mode.py predict "${train[1]}" "$v/pred/full" "$R/pred/full" "$R/control/pred" "$R/control/fixed" $flag
  "${py[@]}" scripts/direct_gather_mode.py score "$PAIR" "$REF" "$R/control/pred" "$R/control/grade" "$R/control/fixed" "$R/control/modal" $flag
  "${py[@]}" scripts/audit_direct_feasibility.py "$v/pred/full" "$R/pred/full" "$R/control/pred" "$R/control/grade" "$R/control/radius" $flag
done
```

### Joint feasibility beyond the training mode

Among the 53 initial drawings with full coverage and a nonmodal reference gather, 29 fail an isolated length bound and six more fail joint closure. A reference-only linear program admits 18 solutions. Fifteen of the returned witnesses also pass the cut check. Requiring the predicted program simultaneously leaves four solutions. Replacing only ratios on correctly oriented predicted gathers by the true amount leaves 13. The measured policy moves from two to 12 under the same intervention. These counts concern feasibility of simultaneous constraints, without a guarantee of successful rematching. The soft projection may still satisfy the reference by violating a predicted instruction. [Full diagnostic](../reports/direct_feasibility_500.csv).

## Does the image inform the amount on a fixed action path?

[Learning Sewing Patterns via Latent Flow Matching of Implicit Fields, Section 4.1](https://arxiv.org/html/2601.17740v1) combines semantic and pixel-level visual evidence. Here we probe two already-trained encoders separately. Hold the generated cell-model paths, program-direct drawings and initial reference matches fixed. Recompute both program readouts on the same generated action history. For the shifted control replace each image vector by that of the preceding design, with wraparound. The action history still contains original image information. These paired shifts test the incremental image input given the generated actions. Projected readouts may also face a distribution change when they read cell-model histories.

First let each readout choose its own gather locations and sides. Then freeze the original cell model's choices and extract the amount channel for the selected side from every readout. The cell replay reproduces the original predictions. On a correctly oriented reference gather with generated donor length A, predicted ratio s and reference ratio r, measure whether the requested receiver lengths differ by at most 3 mm, i.e. A |1/s − 1/r| ≤ 3. This checks amount accuracy before projection. Separately require simultaneous feasible lengths for the full set of predicted and reference rules. This last measure uses privileged information.

| Readout | Correct donors / 986 | Within 3 mm / 772 fixed donors | Nonmodal within / 658 | Compatible isolated bands / 772 | Jointly possible / 153 | Jointly possible with nonmodal gathers / 53 |
|---|---:|---:|---:|---:|---:|---:|
| Cell | 772 | 214 | 118 | 332 | 91 | 4 |
| Cell shifted | 514 | 164 | 67 | 230 | 85 | 0 |
| Projected | 779 | 191 | 86 | 297 | 91 | 2 |
| Projected shifted | 536 | 164 | 86 | 224 | 81 | 0 |

The [amount table](../reports/vertex_amount_500.csv) and [paired differences](../reports/vertex_amount_paired_500.csv) show more correct donor choices for aligned images in both models. The cell model gains 0.100 in-tolerance amounts per input over shifting (95% design bootstrap interval 0.032 to 0.172). The projected gain is 0.054 (−0.016 to 0.120). The two identical counts of 86 are aggregate totals and do not imply identical seam decisions. Among the 177 eligible nonmodal gathers on complete designs, the respective counts are 38, 11, 32 and 21. We retain the cell readout in the fixed-path comparison. Feature replacement alone did not resolve amount prediction.

Run after both frozen backbones, both paired rule predictors, the original joint feasibility check and direct control. Use the cell study's `train` array and the projected study's `args` array. Each contains five paths. The blind folder belongs to the cell model.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/probe_vertex_amount.py predict "${train[@]}" "${args[@]}" "$blind" "$v/pred/full" "$R/control/probe" $flag
  "${py[@]}" scripts/probe_vertex_amount.py score "$R/control/probe" "$R/control/grade" "$R/pred/full" "$R/control/pred" "$R/control/radius" "$R/control/amount" $flag
done
```

## Projected-feature transfer on 500 development images

All three vertex heads replayed the same generated actions. Of 500 inputs, 498 yielded drawings and two hit the action limit. Both failures are counted. The [score table](../reports/transfer_vertex_500.csv) contains the full set of outcomes under independent checking.

| Coordinate training | Projection | Complete | T2 | Strict T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Position | Equal | 166 | 100 | 66 | 64 | 37 | .7196 | .7130 |
| Position | Measured | 166 | 112 | 77 | 76 | 49 | .7225 | .7090 |
| Position | Program | 166 | 120 | 85 | 83 | 56 | .7220 | .7125 |
| Measured direct | Equal | 177 | 133 | 82 | 78 | 48 | .7175 | .7063 |
| Measured direct | Measured | 177 | 141 | 93 | 89 | 59 | .7209 | .7121 |
| Measured direct | Program | 177 | 152 | 101 | 98 | 68 | .7202 | .7105 |
| Program direct | Equal | 167 | 138 | 81 | 79 | 47 | .7173 | .7091 |
| Program direct | Measured | 167 | 143 | 91 | 90 | 58 | .7207 | .7057 |
| Program direct | Program | 167 | 155 | 99 | 99 | 67 | .7203 | .7032 |

**Controls.** In the [within-image comparisons](../reports/transfer_vertex_t2_sources_paired_500.csv), fixing program-direct drawings and replacing equality with the learned program gained 20 verifications with no loss (+4.0 percentage points, paired 95% interval 2.4 to 5.8). Against measured projection the gain was nine with no loss (+1.8 points, 0.8 to 3.0). Replacing both measured components with both program components gained 11 and lost one (+2.0 points, 0.8 to 3.4). At fixed program projection, the coordinate training substitution gained two and lost one. The alternative with measured coordinate supervision therefore deserves retention.

**Fidelity.** Against position training with equality projection, switching both the training loss and policy to program supervision added 35 verifications with zero losses. Mean IoU changed by +0.00069 (−0.00091 to +0.00229) and F1 by −0.00983 (−0.01879 to −0.00106). The measured-direct coordinate head with program projection gained 34 verifications with zero losses and a mean F1 change of −0.00253 (−0.01222 to +0.00708). A small interval around the difference is not a test of equivalence.

**Effect of the image representation.** At fixed program-direct training and program projection, [projected versus cell features](../reports/vertex_transfer_paired_500.csv) increased IoU by 0.02350 (0.01335 to 0.03364). Independent T2 changed from 156 to 155. Verification changed from 87 to 99 (26 gains and 14 losses, two-sided exact p = 0.0807). This is a second representation of the same development images. Both models use the same seed and split.

**Where success stops.** The [projected replay](../reports/transfer_vertex_t2_sources_500.csv) gave 238 native passes, 157 transferred, 155 independently matched and 99 strict. All 99 strict cases verified. Of the 166 generated graphs exactly matching the target, 112 also had complete initial correspondence, and 67 verified. On the 111 unseen inputs, seven had complete correspondence, four verified and zero verified with exact structure.

To reproduce the cross-feature table, keep the cell experiment's paths. Let `Q` point to the projected transfer study.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/compare_vertex_transfer.py "$R/control/replay" "$Q/full/grade" "$Q/full/draw" "$R/control/pred" "$R/control/grade" "$v/score/full" "$Q/cross" $flag
done
```

### Projected model with a fixed gather amount

On the same program-direct drawing use the direction and location decisions of each readout and recompute the projection with the single training mode. The [overall results](../reports/transfer_gather_mode_500.csv) retain the two action-limit failures. The [matched-operation groups](../reports/transfer_gather_mode_changes_500.csv) classify only the 498 parsed drawings.

| Role predictor | Amount | Reference errors | T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Measured | Fixed 1.10 | 1,405 | 154 | 101 | 69 | .7180 | .7108 |
| Measured | Learned | 1,350 | 143 | 90 | 58 | .7207 | .7057 |
| Program | Fixed 1.10 | 1,385 | 158 | 102 | 70 | .7179 | .7089 |
| Program | Learned | 1,306 | 155 | 99 | 67 | .7203 | .7032 |

With program roles, learning the ratio [gained no verifications and lost three](../reports/transfer_gather_mode_paired_500.csv) relative to the constant. It reduced matched seam errors by 79 and improved mean IoU by 0.00243 (0.00114 to 0.00370). The 23 complete designs with only modal reference gathers all verified with the fixed amount and 20 verified with the regressed amount. Among 57 complete designs containing other ratios, none verified with either choice. Among the other 87 complete designs, 79 verified under either program policy. Holding the amount fixed, switching measured roles to program roles gained only one verification. The groups do not identify a unique cause for all errors, since the predicted roles and edges can be wrong as well.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/transfer_gather_mode.py predict "$root/projected/full/data" "$Q/full/draw" "$Q/modal_fixed" $flag
  "${py[@]}" scripts/transfer_gather_mode.py score "$PAIR" "$REF" "$Q/full/draw" "$Q/full/grade" "$Q/modal_fixed" "$Q/modal_score" $flag
done
```

### Which nonmodal designs are geometrically attainable?

The [projected joint feasibility table](../reports/transfer_feasibility_500.csv) repeats the isolated interval and shared-vertex tests on each drawing's own complete initial correspondences. The number of complete cases changes with the drawing. The three rows therefore describe different subsets. The constraints within a row refer to the same initial addresses. The two rejected paths stay in the 500-input totals and have no matched operation group.

| Coordinates | Fully matched with nonmodal gather | Individually blocked | Further joint failure | Reference feasible | Reference and predicted program feasible | Jointly feasible after correcting amounts |
|---|---:|---:|---:|---:|---:|---:|
| Position | 58 | 40 | 6 | 12 | 1 | 8 |
| Measured direct | 63 | 42 | 1 | 20 | 1 | 14 |
| Program direct | 57 | 35 | 1 | 21 | 1 | 14 |

For program-direct drawings, 15 of the 21 reference witnesses pass the cut test. Correcting only the predicted magnitudes on the right pairs and donor sides gives 14 joint solutions, eight of whose returned witnesses pass cutting. Joint feasibility is more restrictive than grading a soft solver that may compromise its supplied rules. This intervention neither regenerates the drawing nor supplies a usable test-time correction. No head verified a complete design with a matched nonmodal gather under program projection.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_transfer_feasibility.py "$Q/full/draw" "$Q/full/grade" "$Q/radius" $flag
done
```

The [receiver experiment](receiver.md) subsequently tests whether supplying both corners with predicted receiver length and gather ratio improves the attainable set and verified free generation. It includes the constant control, swapped amounts and an image-shift diagnostic.
