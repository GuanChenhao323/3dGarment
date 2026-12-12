# Learning from generated stitch contexts

[The confidence experiment](gather-gate.md) decreased false gather predictions but suppressed many correct declarations. The relation head learned on annotated action sequences and then saw the plain generator's own actions. We test this mismatch by changing which hidden states the head sees in training. The seam targets, their number and training schedule stay fixed. The source of supervision remains the original program.

[SewFusion, Eq. 7](https://arxiv.org/html/2609.23548v1) uses generated topology as conditioning for geometry training. Here a training target is an operation with two directed edge addresses. A generated start index need not identify the same edge as the annotated start index. We therefore test correspondence before transferring any supervision. This is in-sample replay from the frozen generator that trained on these images. Its errors may differ from errors on new inputs.

## Correspondence

1. Run the plain generator with the legal action mask on blocks of 128 training images. Reconstruct labelled panel vertices from the original training arrays. Reconstruct generated panels using only the generator's own actions and predicted continuous outputs.
2. Group by edge count. Subtract each panel's mean vertex position. For each candidate panel pair take the minimum mean squared vertex distance over cyclic rotations. Solve a one-to-one linear assignment within each group. Accept a match only when that panel and cyclic offset are a unique minimum in both directions within a squared-distance tolerance of 0.000001 square mm.
3. Require both edge endpoints of a proposed stitch to index one reference stitch and the flip flag to agree. Record the two stitch indices and whether edge order must be swapped.
4. Cross-check with the original evaluator's centroid-aligned Chamfer panel assignment followed by a separate sampled-curve assignment for edges. Both assignments must give exactly the same stitch indices and side order. Identical action sequences and failed generations keep every original training state. A missing or conflicting assignment also keeps the original state. We never infer a negative label from a missing match.

The fast match alone required at least 100 candidates on changed sequences and at least 95% confirmation. It failed this training-only check. The revised experiment requires explicit agreement for **every** replacement, including later blocks. Agreement measures consistency of two geometric heuristics. Both can confuse repeated or symmetric panels.

## Training pilot

All 128 drawings were generated. Twelve had exactly the annotated action stream. On the remaining 116, only 953 of 1,200 proposed correspondences were confirmed (79.42%) with 195 unsupported and 52 conflicting. Of the confirmed pairs, 271 had different stitch indices. There were no accepted side reversals in this block. Unit tests exercise reversal and asymmetric classes.

| Reference role | Labels in changed designs | Candidates | Accepted | Coverage |
|---|---:|---:|---:|---:|
| Equal | 2,689 | 989 | 830 | 30.9% |
| Ease | 266 | 57 | 37 | 13.9% |
| Gather | 764 | 154 | 86 | 11.3% |
| All | 3,719 | 1,200 | 953 | 25.6% |

The [coverage audit](../reports/training_contexts_128.csv) compares the program labels at both proposed destinations of a conflict after aligning side order. All 52 conflicts gave the same class and log amount within 0.000001. Conflicting addresses are still excluded. The low transfer rate on gathers is a limitation of the intervention. Only 89 designs actually received new states.

The two-epoch training check used all 3,971 labels including unchanged designs. It verifies feature extraction, assignment, gradient updates and paired training order. It does not measure validation performance.

## Development comparison

Train both 12,677-parameter heads using identical initialization, AdamW settings and all 18 archived epoch orders. The teacher must reproduce every original program-head parameter and its predictions on the 500 validation drawings. For each approved replacement, the other arm takes the two generated edge states in reference order and trains against the same reference label at the same row. No label is copied twice. This preserves the number of gradient updates. Obtaining generated training states has additional offline cost.

Freeze the conditional magnitude network and the equality policy for ease. If the predicted directed gathers coincide with the teacher, reuse the sealed median projection. Reuse the equality solution if all gathers disappear. Otherwise evaluate the frozen magnitude network at the new directed addresses, use median ratios and apply the same [protected projection](protected-projection.md). Inference has no access to reference operations. After sealing all decisions, check the original matches and rematch the edited outlines.

The role criterion is fewer false gathers on ordinary seams while retaining at least the teacher's count of correctly directed gathers. Report the missed, reversed and unmatched proposals separately. Include original-match errors by role, T2, whole verification, IoU, stitch F1, Chamfer distance and training-unseen topology results even if the role criterion fails. The opening-state head is used only for an eight-case software check of the scorer. Its output is separate from the new predictions.

## Reproduction

Use the [training inputs](pair-readout.md), [magnitude model](gather-distribution.md) and [archived solutions](protected-projection.md). All new outputs must stay in private storage under the server home directory. Reuse the existing training geometry, image descriptors and validation records. Run one CPU thread with no GPU.

```bash
set -e
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cpu=$(python -B -c 'import os; print(min(os.sched_getaffinity(0)))')
py=(nice -n19 taskset -c "$cpu" python -B)
d="$OUT/anonymous/full"
r="$d/readout"
u="$r/distribution"
j="$u/protected"
c="$r/context"
train=("$FEATURES" "$d/data" "$d/fit" "$d/plain")
"${py[@]}" scripts/align_training_contexts.py "${train[@]}" "$c/audit" --first
"${py[@]}" scripts/consensus_contexts.py "${train[@]}" "$c/audit" "$c/map" --first
"${py[@]}" scripts/audit_training_contexts.py "$d/data" "$c/map" "$c/coverage/pilot" --small
"${py[@]}" scripts/train_replay_contexts.py "${train[@]}" "$r/fit" "$c/map" "$c/pilot" --small
projection=(project "${train[@]}" "$d/plain_pred" "$r/pred" "$c/full" "$u/fit" "$u/pred")
grading=(score "$PAIR" "$REF" "$d/plain_pred" "$r/pred" "$c/full" "$d/plain_score" "$r/free" "$j/solve" "$j/grade")
"${py[@]}" scripts/evaluate_replay_contexts.py "${projection[@]}" "$c/probe/solve" --probe --first
"${py[@]}" scripts/evaluate_replay_contexts.py "${grading[@]}" "$c/probe/solve" "$c/probe/score" --probe --first
"${py[@]}" scripts/consensus_contexts.py "${train[@]}" "$c/audit" "$c/map"
"${py[@]}" scripts/train_replay_contexts.py "${train[@]}" "$r/fit" "$c/map" "$c/full" --pred "$d/plain_pred" --rules "$r/pred"
"${py[@]}" scripts/audit_training_contexts.py "$d/data" "$c/map" "$c/coverage/full"
for flag in --first ""; do
  "${py[@]}" scripts/evaluate_replay_contexts.py "${projection[@]}" "$c/main/solve" $flag
  "${py[@]}" scripts/evaluate_replay_contexts.py "${grading[@]}" "$c/main/solve" "$c/main/score" $flag
done
```

## Full training correspondence

Of 10,000 training inputs, 116 generations reached the length limit and 2,022 reproduced the action sequence. Keep their original supervision. Across the remaining 7,862, the [full audit](../reports/training_contexts_10000.csv) found 78,072 candidate matches for 255,169 stitches. The second matcher lacked support for 11,406 and disagreed on 4,929. Among conflicts, 14 had different oriented classes and another ten had different log amounts. No conflicting match was used.

| Declared role | Stitches on changed sequences | Confirmed | Fraction |
|---|---:|---:|---:|
| Equal | 187,358 | 53,497 | 28.55% |
| Ease | 19,805 | 2,594 | 13.10% |
| Gather | 48,006 | 5,646 | 11.76% |

The substitution affected 5,782 designs and 61,737 stitches. In 21,835 cases the stitch index changed and in 30 the sides swapped. The low coverage on gathers limits the extent to which a change in training context can address missed or reversed gathers. The original head reproduced the reference weights and predictions, and both arms used 301,662 targets per epoch.

## Development result

Only 80 of 500 inputs required a fresh projection with the replay head. The [directional counts](../reports/replay_context_roles_500.csv) meet the stated aggregate role criterion. False gathers fell from 187 to 178, correctly directed gathers rose from 690 to 692, and reversals stayed at 20. Unmatched proposals fell from 1,523 to 1,509. Only twelve designs had a different false gather count. Nine improved and three regressed ([paired effects](../reports/replay_context_role_effects_500.csv), two-sided sign p = 0.146).

The [independent errors](../reports/replay_context_summary_500.csv) declined from 1,454 to 1,447. Among ordinary seams 10 errors were fixed and two introduced. Among nonmodal gathers one was fixed and two introduced ([address counts](../reports/replay_context_seams_500.csv)). The mean paired change was −0.014 errors per input with a 95% design bootstrap interval of −0.034 to +0.002. There were no changes in which designs passed T2 or whole verification ([comparisons](../reports/replay_context_contrasts_500.csv)). On 111 inputs with unseen topology, correctly directed gathers fell from 146 to 145. Both heads had 436 independent errors and zero verified designs there.

Keep the original head as the comparison point. The improvement on ordinary seams is small and the replay intervention did not resolve the generalization or nonmodal gather failures.
