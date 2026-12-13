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

## Which method wins depends on who supplies the rules

![Native T2 and independent verification across both decoders and five projection policies](../paper/completed_pairs.svg)

The development replay of the proposed primary contrast compares Joint Full to the unsolved geometry baseline. Native T2 changed from 0 to 163 passes out of 500, a difference of 32.6 percentage points (95% paired interval 28.6 to 36.8, two-sided exact McNemar p = 1.71 × 10⁻⁴⁹). All unsolved drafts failed T2 in both arms. This comparison combines a change in generator, a projection and a change in the declarations used to judge the output. It cannot isolate the contribution of learning rules. The same comparison reduced panel IoU from 0.7065 to 0.6857 and stitch F1 from 0.7115 to 0.6934. We retain 15 missing base paths and 22 missing Joint paths in the denominators.

The comparison on **identical Joint drafts** is more informative.

| Method | Native T2 | Independent T2 | Strict T2 | Verified | Verified and exact |
|---|---:|---:|---:|---:|---:|
| Equal | 136 | 106 | 67 | 66 | 40 |
| Fixed | 139 | 127 | 87 | 86 | 60 |
| Pred | 155 | 126 | 87 | 86 | 60 |
| Full | 163 | 119 | 86 | 80 | 56 |

Full gained 30 native passes and lost six relative to Fixed. Under independent transfer, it gained one and lost nine. Of the 163 native Full passes, 44 fail the independent test. Of 119 independent passes, 33 lack a complete match. Of the remaining 86 strictly passing designs, six fail at least one further verification check. Only one of the 80 verified designs uses an unseen graph and that design lacks an exact topology match. In the 303 nonmodal cases, Full has 31 native passes, three independent passes and no strict passes. Reporting the native metric alone would favor the more expressive method on examples where the common reference disagrees.

[Native and transferred counts](../reports/completed_native_500.csv) and [paired tests](../reports/completed_native_pairs.csv) use the same image ranks. For native replay, predicted operations are parsed, expanded and checked on solved coordinates. No reference label enters that graph. The unsolved and equality controls use the checker without a supplied intent graph. The paired table stores exact-test probabilities to eight significant figures as p_significand × 10^p_exponent. A zero in a ppm column can be a rounding result.

## The complete program and the remaining bottlenecks

Across the Joint free drafts, full projection corrected 3,892 initial seam violations and introduced 104, leaving 1,666 among 8,494 matched stitches. Equality alone left 1,662. Joint Full verified 80 designs versus 66 for equality, gaining 19 and losing five. The change was +2.8 percentage points (95% paired interval +1.0 to +4.8). Per-stitch and whole-design metrics answer different questions. Fewer failures on some garments can move them below the pass threshold even when total errors elsewhere rise.

Joint Full improved on Detached Full by 13 gains and two losses. The extra 11 verifications came with 11 fewer complete initial correspondences, 0.0179 lower panel IoU and 0.0173 lower stitch F1. Against the fixed 1.10 heuristic on identical Joint drafts, Full gained one and lost seven. This experiment does not establish an advantage over that heuristic or support a claim of preserved fidelity.

### What if every drafting rule were available?

| Decoder | Initial complete | Raw verified | Full verified | Reference verified | Reference verified on nonmodal |
|---|---:|---:|---:|---:|---:|
| Detached | 180 | 0 | 69 | 96 | 10 / 62 |
| Joint | 169 | 0 | 80 | 100 | 10 / 54 |

Every Full verification was also a reference verification on the same initial draft. Within the 169 complete Joint cases, replacing the predicted program rescued 20 designs. The reference solver still left 265 seam violations and 69 unverified designs. These are conditional results under the current 10 mm solver. They do not bound all possible solvers. No Free drawing on the 93 unseen nonmodal cases had a complete initial correspondence. There are no eligible reference interventions in that subset.

See the [development endpoint](../reports/completed_endpoint_500.csv), [paired comparisons](../reports/completed_endpoint_pairs.csv), [privileged subset](../reports/completed_diagnostic_500.csv), [same-draft comparisons](../reports/completed_same_draft_pairs.csv), and [verification audit](../reports/completed_verification_500.csv).

### Why did executing ease reduce verification?

On the Joint free drafts, 437 matched calls identified a true ease seam. Of these, 392 named the correct side. There were also 119 false positives, 157 missed ease seams and 228 calls with no correspondence. The [operation audit](../reports/completed_calls_500.csv) separates unmatched calls from false positives.

We replayed the 19 decoder–design pairs whose verification changed between Pred and Full. This is a selected, post-hoc diagnostic using privileged labels. It leaves all other operations untouched, including missing ease predictions. We changed one more aspect at each step on the same initial drawing.

| Intervention on predicted ease calls | Recovered among 10 Detached losses | Recovered among 7 Joint losses |
|---|---:|---:|
| Original Full | 0 | 0 |
| Revert false ease calls to equality | 6 | 2 |
| Also correct the side on true ease calls | 8 | 4 |
| Also substitute the reference upper limit on those calls | 10 | 7 |

Both models also gained one verification from executing predicted ease. Each gain survived the three corrections. Five of the seven Joint losses originally passed independent T2 but failed the directed residual check. This small [replay](../reports/completed_ease_replay.csv) establishes that incorrect sides and upper limits can matter even when T2 passes. The result depends on intervention order and gives no estimate of how often a blind system would recover those designs.

## Research decision

Keep the previous late classifier and the 1.10 heuristic as controls. The current data support the value of distinguishing gathered seams from plain seams, while the gain attributable to a continuous amount remains unproven. An upper limit on ease defines a feasible interval. A solver can preserve equality when the side is uncertain and permit positive ease only within a conservatively predicted bound. A direct test would compare interval prediction, equality and the current point estimate with the gather requests, geometry and motion budget held fixed. It must also count lost correct passes and the resulting changes in contour fidelity. In parallel with that method question, the lack of complete correspondence on the 93 hard cases remains an obstacle even to testing the solver there.

Related approaches use different inputs. [PatternGSL](https://arxiv.org/abs/2606.24564) represents panel boundaries and explicit stitch topology for image reconstruction. [Rodriguez](https://arxiv.org/abs/2610.20651) predicts sewing correspondences and construction properties from existing vector patterns. Here the image generator chooses both referenced edges before predicting a directed length relation. This is an internal comparison with a common drawing network and solver. No external method was evaluated in these tables.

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
  "${py[@]}" scripts/replay_ease_changes.py "$PAIR" "$REF" "$P" "$D" "$G" "$E" "$C/ease" $flag
  "${py[@]}" scripts/audit_completed_pairs.py "$P" "$D" "$G" "$E" "$C/audit" $flag
  "${py[@]}" scripts/replay_completed_t2.py "$P" "$D" "$G" "$E" "$C/native" --workers 3 $flag
done
python -B -m unittest discover -s tests -p test_unique_prefix_tables.py
python -B -m unittest discover -s tests -p test_completed_tables.py
python -B scripts/plot_completed_pairs.py
```

The [dated record](../reports/daily/2026-12-13.md) identifies the runs. Rank, design linkage, unmodified candidate beams, separate unprojected and solved drawings or replayable displacement steps, and individual checks remain in the server archives. The repository contains the aggregate tables, implementation, tests and documentation for this study.

## How much directed ease can a conservative solver retain?

We kept the **same full declarations** in four policies. Zero uses the earlier Pred coordinates, with ease treated as equality during optimization. Full uses the directed solution. Global and Panel interpolate the two solved displacements with one weight per design or per panel. These are exploratory development comparisons on the same drafts. The predictions and the interpolation stage have no access to transferred labels.

For lengths D and R and nonnegative ease cap c, the directed residual is max(0, D/(1+c) − R, R − D). Equality or uncertain ease direction gives worst case |D − R|. We bounded that quantity on predicted ease edges and the declared residual on all edges by the greater of 2.99 mm and the respective Zero value. This bounds the worst case. It cannot guarantee every individual directed decision if the initial absolute gap already exceeded tolerance, or protect against a mistaken gather.

Stitched edges retain their directions and scale uniformly. Each length is affine along its panel's interpolation, even on a curve. A linear program maximizes the sum of weights on ease panels, with a total penalty of at most 0.0001 on other panels. Convexity preserves the 10 mm panel motion budget. We reconstruct the shapes and check actual lengths, cutting defects and degenerate edges, halving the step up to three times before falling back. Neither bounded policy needed backtracking. The original rejected generations remain in all denominators.

| Joint policy | Changed designs vs Zero | Native T2 | Independent T2 | Verified | Mean IoU | Stitch F1 | Fixed / harmed joins vs Zero | Usable excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | 0 | 160 | 126 | 86 | .685399 | .694409 | 0 / 0 | 12 |
| Full | 188 | 163 | 119 | 80 | .685658 | .693389 | 16 / 79 | 222 |
| Global | 11 | 160 | 126 | 86 | .685409 | .694409 | 0 / 0 | 12 |
| Panel | 50 | 160 | 126 | 86 | .685432 | .694409 | 1 / 0 | 12 |

The [summary](../reports/bounded_ease_500.csv) counts fixed and harmed joins relative to **raw** coordinates. The [audit](../reports/bounded_ease_audit.csv) and table above compare against **Zero**, with the same initial correspondence. Of 784 Joint ease predictions, 556 had reference matches and 392 agreed in type and direction. Usable excess counts this last subset where the donor exceeds the receiver by more than 3 mm and the directed reference residual is at most 3 mm. It measures compatibility with allowed ease, without implying that the reference requires a particular excess. Full gained 212 and lost two such joins. Neither conservative variant gained any. Once Zero lies inside the equality band, the guard rules out moving that stitch beyond 3 mm by construction.

The [paired decisions](../reports/bounded_ease_pairs.csv) show identical Joint verification sets for Zero, Global and Panel. In the stopped-gradient arm Panel gained one design over Zero (79 vs 78) and the single fixed join was outside the correctly oriented ease subset. The fixed 1.10 baseline already verified 80. These results do not justify selecting the bounded method. A useful follow-up should test whether selectively allowing excess on reliably classified joins can preserve true directed slack without the extra reference failures. The nonmodal coverage failure remains upstream.

Run after the archived paired study using the variables above.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/solve_bounded_ease.py "$P" "$D" "$C/bounds" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_bounded_ease.py "$PAIR" "$REF" "$C/bounds" "$C/native" "$P" "$D" "$G" "$E" "$C/bounds_grade" --workers 3 $flag
  "${py[@]}" scripts/audit_bounded_ease.py "$P" "$D" "$C/bounds" "$E" "$C/bounds_grade" "$C/bounds_audit" $flag
done
python -B -m pytest -q -p no:cacheprovider tests/test_bounded_ease.py tests/test_bounded_tables.py
```
