# S436. Greater numerical coverage yields few additional image predictions

[Protocol](receiver-joint-choice.md) · [Predictor](../experiments/structure/receiver_joint_choice.py) · [Independent scoring](../experiments/structure/grade_receiver_joint_choice.py) · [Scores](../reports/receiver_choice_scores.csv) · [Availability](../reports/receiver_choice_support.csv) · [Pairs](../reports/receiver_choice_pairs.csv) · [Intervals](../reports/receiver_choice_intervals.csv) · [Decision](../reports/receiver_choice_gate.csv)

We froze the [minimax dictionary](receiver-cover-results.md), the original generated Height boundaries, every partner and flip, and every ordered instruction label. Labels include the donor and the distinction between fixed and variable gathers. The predictor can change only numerical values for the same vector of labels. This addresses an ambiguity in the larger 262-design upper bound, which also permits changes in free-edge addresses and instruction labels.

Of 500 designs, 364 had at least one numerical choice and 354 had several. In 109 designs with a choice no training pattern contained all the required variable labels at their emitted addresses. We used a global vote at each label for these designs. Of the 255 with shared support, 128 had at least 32 examples. We ranked the shared examples by cosine similarity using the original standardized image inputs. The closest 32 or fewer received descending integer weights.

Separate maximized the weight covered independently at each label. Joint maximized the weight of training rows satisfying all variable requests at once. We represented accepted training rows by bit masks, intersected them across labels and kept the best partial path at each distinct intersection. Joint strictly improved this neighborhood objective on 108 designs and tied on 147. Shift changed only the image used to rank neighbors, keeping the emitted structures, labels and fallback. It changed the final commands on 148 designs.

| Method | Commands changed | Full signed program | Exact boundary and program | Full named program |
|---|---:|---:|---:|---:|
| Original median | 0 | 119 | 78 | 77 |
| Global vote | 334 | 119 | 79 | 78 |
| Separate | 338 | 122 | 83 | 81 |
| Joint | 333 | 122 | 82 | 81 |
| Shift | 333 | 120 | 81 | 79 |

Joint gained six signed programs and lost three against Median (+0.6 percentage points, 95% paired contour interval −0.60 to +1.74). Against Separate it gained two and lost two. Against Shift it gained six and lost four. No advantage over Separate was established and the prespecified increase of five designs over Median was missed. We did not run the gated drawing comparison. The Exact column is a secondary endpoint. All arms achieved two exact programs on the 111 unfamiliar contours and zero on 42 unfamiliar panel graphs.

## What remains possible at the generated labels?

With a reference selecting only numerical values, 189 of 500 designs could meet the signed program test and 121 could also match the exact boundary. Ignoring the numerical test raised these counts to 201 and 129. Joint thus missed 67 possible signed successes with labels fixed. The difference between 262 in S435 and 121 here concerns boundary and label choices together. It cannot be attributed solely to the numerical reader or solely to type prediction.

On the 42 unfamiliar graphs Height recovered six signed sewing orders and four exact boundaries, but no complete set of types and directions even before the numerical test. A perfect numerical selector cannot rescue these structures at their emitted labels. The [earlier role audit](rank-command-capacity-results.md) found five donor-compatible assignments on these six signed orders when it could change the labels. The next decision should test relabeling at fixed structure using independent supervision and a geometry-only control.

Two nearby reconstruction settings clarify the control. [AutoSew](https://arxiv.org/abs/2602.22052) uses graph context and optimal transport to infer stitch relations from existing geometry. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) first infers panel connectivity and then seam correspondences. A fair comparison here must use generated panels and distinguish finding a partner from assigning an operation, a donor and a numerical allowance. Neither reconstruction score is directly comparable with the program scores above.

## Reproduction

Start with [S435](receiver-cover-results.md#reproduction) and the frozen Height inputs. Keep the scoring reference outside the prediction command. Set one CPU thread and disable GPU use.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.receiver_joint_choice "$FT" "$DATA" "$PAIRED" "$ROOT" "$TOWER" "$CELLS" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_receiver_joint_choice "$ROOT" "$PAIRED" "$REFS" $f
done
python -B -m pytest -q -p no:cacheprovider tests/test_receiver_joint_choice.py tests/test_receiver_choice_tables.py
python -B paper/plot_receiver_capacity.py
```

Revisions d4baff33 and 1bc3a452. Prediction and evaluation receipts `52e47ed2283f0b4c9f97d3b1eb2f62cefdeb82ec11099349175b83de0a6bf787` and `cee4dc2c0c01fae4761b2b693a6b573ab761775f5760a04040cadbda846a1db6`.
