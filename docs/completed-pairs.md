# When should a generated seam acquire its drafting rule?

A generator can predict a gather when it encounters the first participating edge, wait until the second edge fixes the pair, or leave the decision to a later drawing model. We test whether emitting a rule as soon as both edge addresses exist preserves more of the requested design and improves drafting consistency. All runs here use the same 500 development images. The reserved 2,000-image study remains unopened.

## Does carrying a gather flag consume candidate slots?

In the [early decision experiment](opening-bits.md), several possible histories of the same seam structure occupied separate positions in a beam. We repeated decoding with the same checkpoints, width eight, grammar and mean log-probability selection. At each step we group action prefixes that agree after removing the order or gather bit. We keep the highest original log probability in each group before pruning to eight. The winning history retains its original symbols and recurrent state. Since the retained parents are already distinct under this normalization, only children of the same parent with the same flip can collide. We compare both sibling scores after normalization over the vocabulary and discard the smaller one, breaking ties in favor of the lower symbol. This procedure does not renormalize likelihoods.

| Model | Designs with duplicate normalized paths before | Distinct graphs before → after | Any exact before → after | Selected exact before → after |
|---|---:|---:|---:|---:|
| Plain | 2 | 3,165 → 3,175 | 269 → 269 | 183 → 183 |
| Canonical | 0 | 3,074 → 3,074 | 254 → 254 | 176 → 176 |
| Typed | 262 | 2,483 → 3,088 | 244 → 248 | 167 → 166 |

Graph counts sum unique cyclic sewing graphs within images. Two different normalized sequences can still have isomorphic graphs. Canonical replayed every retained sequence, probability and selection. Typed gained 810 graphs and lost 205, with four gains and zero losses in exact candidate coverage (two-sided paired sign test, p = 0.125). It lost one correct selection. Among 93 unseen graphs containing a nonmodal gather, Typed's candidate coverage stayed at 3 and its top choice at 1. Diversity recovered much more than exact coverage. The next experiment keeps the original beam.

[Coverage counts](../reports/unique_prefix_500.csv) and [paired effects](../reports/unique_prefix_pairs.csv) include the failed designs.

## A relation head on completed pairs

The generator emits panel boundary actions and points back to pending seam endpoints. For an opening at position i and a closing pointer at j, we read the two hidden states **after** consuming those actions. The state used to predict action i would still lack its edge decision. Training pairs are formed by compiling the training action sequence. At inference the network receives only the image features and its own actions. A missing path produces no relations and remains a failure.

The shared relation head is evaluated on both concatenations of the endpoint states. Averaging the two equality logits makes equality invariant to swapping the stored endpoints. The remaining logits describe the two possible directions of ease and gathering. They exchange roles under a swap, as do their associated continuous outputs. Training uses program declarations indexed at the opening position. Its objective adds 0.25 times the relation loss to the action negative log likelihood. The relation loss is 0.4 times classification cross entropy plus a smooth L1 term on the selected log amount, with zero amount penalty for equality.

* **Detached** trains the head with gradients stopped at the pair of states. The image-to-action weights reproduced Plain exactly on both the 128-design pilot and the full 10,000-design run. This enables reuse of its original blind paths.
* **Joint** allows that same loss to update the action decoder. The two runs use identical initial parameters, images, batches, training order, gradient clipping per module, 18 epochs and 301,662 seam labels per epoch. The decoder contains 382,737 parameters. Its shared head adds 12,677 in each arm. The downstream vector and curve predictors remain frozen. Joint training here couples action and rule prediction. It does not backpropagate through the geometric solver or train the image encoder.

Program supervision includes 55,096 gathered and 22,573 eased seams per epoch. Within the two 500-image sets of blind predictions, Detached emitted 2,326 gathers and 890 ease limits. Joint emitted 2,321 gathers and 784 ease limits. These counts include programs on generated paths before checking against reference matches.

| Model | Valid paths | Oriented matches | Exact graphs | Any exact among eight | Exact / 93 hard cases |
|---|---:|---:|---:|---:|---:|
| Detached | 485 | 267 | 183 | 269 | 0 |
| Joint | 478 | 267 | 177 | 255 | 1 |

Joint gained 15 correct selections and lost 21. Its selected exact graph difference was −1.2 percentage points (95% paired bootstrap interval −3.6 to +1.2). Its candidate coverage difference was −2.8 points (−5.0 to −0.6). Each run included an exact candidate on three of the 93 hard cases. See the [structural replay](../reports/completed_structure_500.csv) and [contrasts](../reports/completed_structure_pairs.csv).

## What the solvers see

Free vector drafts are generated once per selected path. For each decoder we compare five policies on these same starting coordinates. All solved variants use the same 10 mm per-vertex L1 bound and independently recheck the geometry. Equal lengths is the main reference-free geometric control. The 1.10 control already receives predicted gather identities and donor directions. It isolates the amount prediction.

| Policy | Gather side | Gather amount | Ease |
|---|---|---|---|
| Raw | No projection | No projection | No projection |
| Equal | All joins treated as plain | 1 | Plain |
| Fixed | Predicted | 1.10 | Plain |
| Pred | Predicted | Predicted | Plain |
| Full | Predicted | Predicted | Predicted direction and upper limit |

A separate **Late** variant applies Pred at closure and again during projection. Its initial drawing changes, so it is reported separately. We also compare the previous frozen classifiers on the Plain paths. As a privileged diagnostic we replace the entire request list with transferred reference operations only where the initial match covers all generated and all reference stitches. The diagnostic cannot supply missing partners. It uses the same motion constraints and can still fail.

## Which success is being counted?

The [E1 evaluator](../sewable/eval/protocols.py) checks a method's own pattern and declared graph. The native T2 check and reference check are run separately. In the latter, a geometry-based correspondence transfers the independent operations at the start of the solve. Unmatched generated joins default to equality. At least one reference match is required. We hold the transfer fixed during the comparison, then rematch independently after solving.

1. **Native T2** measures agreement with the emitted rules, using plain seams for geometry-only outputs.
2. **Independent T2** checks the transferred rules, including ease allowances. This can still pass on a partial match.
3. **Strict T2** also requires complete initial correspondence.
4. **Verified** additionally requires cut safety, directed residuals within 3 mm before and after rematching the solved output, and stable correspondence.

A prediction can pass one check and fail another. We use the paired two-sided exact McNemar test for binary comparisons and 10,000 paired bootstrap resamples of images for intervals. These are exploratory results on a repeatedly inspected development split. One seed and multiple comparisons preclude a confirmatory claim.

## Does predicting the ratio improve on a constant?

These comparisons keep the previous approximation of ease as equality to isolate the gather channel. Raw outlines are the same for the first three policies within each decoder.

| Decoder | Policy | Complete | Independent T2 | Verified | Verified and exact | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Detached | Equal | 180 | 103 | 63 | 38 | 0.7022 | 0.7158 |
| Detached | Fixed | 180 | 118 | 80 | 56 | 0.7026 | 0.7177 |
| Detached | Pred | 180 | 115 | 78 | 54 | 0.7034 | 0.7093 |
| Joint | Equal | 169 | 106 | 66 | 40 | 0.6843 | 0.6941 |
| Joint | Fixed | 169 | 127 | 86 | 60 | 0.6847 | 0.6959 |
| Joint | Pred | 169 | 126 | 86 | 60 | 0.6854 | 0.6944 |

On Joint drafts, Pred gained 22 verified designs and lost two relative to Equal. The difference was +4.0 percentage points (95% paired interval +2.2 to +6.0). Fixed and Pred verified **the same 86 designs**. On Detached drafts, replacing the constant by predicted amounts lost two verifications and gained none. The improvement over equality is compatible with a gate identifying gathered joins and their donor side, followed by a constant factor. It gives no evidence of a whole-design advantage for the learned continuous amount.

Using the same Pred rules during closure raised verification from 78 to 96 for Detached and from 86 to 105 for Joint. However the previous frozen classifier and ratio network with Late closure verified 110. Relative to that system, Joint Late gained three verifications and lost eight. Panel IoU fell by 0.0196 (95% interval −0.0288 to −0.0109) and stitch F1 by 0.0239 (−0.0399 to −0.0088). None of these arms verified a design among the 303 with nonmodal gathers. The [geometry results](../reports/completed_geometry_500.csv) and [pairs](../reports/completed_geometry_pairs.csv) retain failures. In the tables, plain denotes Detached and old denotes the frozen classifier on the same Plain paths.

A [matched seam check](../reports/completed_readout_500.csv) isolates part of the gap. On the same 8,974 independent correspondences in Detached drafts, the new relation head identified the correct donor on 639 of 1,089 true gathers. The frozen head identified 852. Joint training closed much of that difference on its own generated drafts (755 versus 758 of 981), although it still made 224 false gather calls versus 162. The two decoders have different matched sets. Their rates cannot be interpreted as a within-seam training effect.

## Reproduction on the server

Use the [opening experiment setup](opening-bits.md#reproduction) with its original A, H, O, Rcv, PAIR, REF, py, base and args variables. Use a fresh C directory under the user's home. No shared dataset needs downloading. The reference archive is supplied to the independent graders only. The small model runs on 128 designs for two epochs. The full runs verify the first eight before processing all 500. The two workers used for the extra reference audit and three for drawing or grading read private archives.

```bash
set -e
mkdir -p "$C" "$HOME/cache"
export TMPDIR="$HOME/cache" CUBLAS_WORKSPACE_CONFIG=:4096:8
U="$C/unique"
P="$C/pred/full"
D="$C/draw"
S="$C/structure"
G="$C/grade"
E="$C/endpoint"
for flag in --first ""; do
  "${py[@]}" scripts/predict_unique_prefix.py "${base[@]}" "$A/full/fit" "$O/pred/full" "$O/full" "$U" $flag
  "${py[@]}" scripts/score_unique_prefix.py "$PAIR" "$REF" "$U" "$O/score" "$O/pred/full" "$C/diversity" $flag
done
for m in small full; do
  opt=()
  if test "$m" = small; then opt=(--small); fi
  "${py[@]}" scripts/train_completed_pairs.py "${base[@]}" "$A/$m/fit" "$C/$m" --cuda "${opt[@]}"
  "${py[@]}" scripts/predict_completed_pairs.py "${base[@]}" "$A/$m/fit" "$A/$m/pred" "$C/$m" "$C/pred/$m" --first
done
"${py[@]}" scripts/predict_completed_pairs.py "${base[@]}" "$A/full/fit" "$A/full/pred" "$C/full" "$P"
for flag in --first ""; do
  "${py[@]}" scripts/score_completed_pairs.py "$PAIR" "$REF" "$P" "$A/full/grade" "$H/grade" "$S" $flag
  "${py[@]}" scripts/draw_completed_pairs.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$D" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_completed_pairs.py "$PAIR" "$REF" "$S" "$D" "$H/grade" "$G" --workers 3 $flag
  "${py[@]}" scripts/check_completed_pairs.py "$PAIR" "$REF" "$S" "$D" "$P" "$E" --workers 2 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_completed_pairs.py "$P" "$D" "$G" "$E" "$C/audit" $flag
  "${py[@]}" scripts/replay_completed_t2.py "$P" "$D" "$G" "$E" "$C/native" --workers 3 $flag
done
python -B -m unittest discover -s tests -p test_unique_prefix_tables.py
python -B -m unittest discover -s tests -p test_completed_tables.py
python -B scripts/plot_completed_pairs.py
```

The [dated record](../reports/daily/2026-12-13.md) identifies the runs. Rank, design linkage, unmodified candidate beams, separate unprojected and solved drawings or replayable displacement steps, and individual checks remain in the server archives. Only aggregate counts, code and documentation are public here.
