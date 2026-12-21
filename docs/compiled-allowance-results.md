# What does an allowance stored before editing buy?

On 90 verified starting drawings, **six more valid edits were accepted without a false approval** when we supplemented the training mode with supported ease requests. Those six changes came from just five designs. When we projected the initial drawings with the new requests, no design gained or lost independent geometric verification relative to mode projection. This is evidence for recording permissions that may matter later. It does not establish that their execution makes the initial geometry more accurate.

![Errors on identical resizes and verification with or without executing each list](../paper/compiled_allowances.svg)

## S33. Learning a permission once

The [protocol](compile-allowances.md) starts at an equality in the training mode for which the original model proposed directed ease. It leaves all other mode requests intact. We walk the donor and receiver boundaries from the proposed join in that order. Each step records a free edge or the partner's local index in order of encounter, boundary size and orientation flag. The key removes names and cyclic starting indices. It still depends on discrete boundary structure, and the upstream generator uses predicted slots.

For each of 10,000 training garments, we take the smallest allowance among occurrences with the same directed key. A different kind or direction contributes zero. With fewer than 20 supporting designs we keep equality. Otherwise, among the sorted values for the key, we use rank ⌊n/20⌋ + 1 counting from one. We cap the proposed amount at this value and retain equality at zero. The resulting ordinary stitch program can be applied repeatedly without the training table. This empirical criterion gives no statistical guarantee on new designs.

Of 154 candidates in 500 drawings, 48 had insufficient support and 80 more had a zero lower limit. We retained 26 at reduced amounts. No candidate had identical neighborhoods on its two sides. Including predicted panel names left 49 sparse and 26 supported. A direction control uses the same positive-support test and keeps the full proposed amount. Open accepts all proposed replacements of equality with ease. Unlike the original predicted list, these policies cannot disallow any edit accepted by the mode. Every strict equality tolerance is contained in the directed ease tolerance.

### Primary edit test

We reused the 1,812 original attempts on the 90 verified mode drawings from [S32](placement-edit-results.md). The other 410 images lacked a verified starting drawing. The reference allowed 250 edits. A complete program on a verified parent requires agreement with all independent requests under the initial correspondence and a residual at most 3 mm on each stored request.

| List | Correct approvals | False approvals | Misses | Mean error per parent | Complete programs |
|---|---:|---:|---:|---:|---:|
| Mode | 240 | 0 | 10 | 1.06% | 71 |
| Original prediction | 242 | 6 | 8 | 0.83% | 82 |
| Open | 248 | 6 | 2 | 0.42% | 81 |
| Direction only | 246 | 0 | 4 | 0.23% | 79 |
| Anonymous limit | 246 | 0 | 4 | 0.23% | 79 |
| Named limit | 246 | 0 | 4 | 0.23% | 79 |

Compared with the mode, mean error fell by 0.83 percentage points (95% contour-group interval −1.81 to −0.17). Five parents improved and none worsened. Among 36 contour groups, five improved and the remaining 31 tied. A two-sided exact sign test on those five gives p = 0.0625. The prespecified screen permitted the projection experiment. The separate criterion for consistent direction across groups failed.

The support test blocked six false approvals and two valid edits among the 14 extra approvals of Open. Each rejection involved a disagreement over kind or direction in training. None depended on sparse data or the numerical cap alone. The direction control produced the same edit decisions by monotonicity and equal totals. We have no evidence for crediting the numerical cap with these gains.

With equality-selected and equality-projected parents the anonymous list missed 41 valid attempts and falsely accepted three (79 parents). On prediction-selected and prediction-projected parents it missed 27 and falsely accepted none (89 parents). The original lists predicted by the model missed 13 and two respectively, with five and one false approvals. A conservative list can be costly on drawings made under another policy. The three cohorts overlap.

[Counts](../reports/compiled_scores.csv) · [Paired effects](../reports/compiled_pairs.csv) · [Reasons](../reports/compiled_changes.csv) · [Support](../reports/compiled_support.csv) · [Screen](../reports/compiled_gate.csv)

## S34. Executing the same stored list

The [projection protocol](project-allowances.md) fixes the mode selector of S29. It chooses Free for 450 designs and Direct for 50. We restore the unsolved drawing and allow 10 mm of motion, or reuse an identical archived solution. All 500 generations remain in the denominator, including 321 without complete correspondence. Here attachment keeps the coordinates obtained by mode projection. Execution starts from the original drawing. Both use the same list for checking compliance and command recovery.

| Requests | Changed lists / coordinates vs mode | T2 | Verified | Full after attachment | Full after execution | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mode | 0 / 0 | 135 | 90 | 71 | 71 | 63 | .741228 | .760344 |
| Equality | 436 / 420 | 122 | 72 | 39 | 39 | 68 | .739277 | .759328 |
| Original prediction | 301 / 292 | 140 | 87 | 82 | 84 | 63 | .741608 | .760849 |
| Open | 76 / 66 | 133 | 84 | 81 | 81 | 63 | .741221 | .760500 |
| Direction only | 25 / 23 | 135 | 90 | 79 | 79 | 63 | .741233 | .760377 |
| Anonymous limit | 25 / 23 | 135 | 90 | 79 | 79 | 63 | .741233 | .760377 |
| Named limit | 25 / 23 | 135 | 90 | 79 | 79 | 63 | .741233 | .760377 |

The anonymous list gained eight complete successes and lost none against the mode (+1.60 percentage points, 95% interval +0.53 to +2.94, 325 contour groups). Seven groups contributed. All eight gains persisted when we kept the mode coordinates. Executing the list changed neither the verified set nor the full successes relative to attachment. The execution criterion failed. Compared with the original prediction, five full successes were lost and none gained. Only one of the 111 unfamiliar contours and none of 42 unfamiliar graphs succeeded under the anonymous list. We retain the editing result and stop this route to improving the initial projection.

[Counts](../reports/allowance_projection.csv) · [Paired changes](../reports/allowance_pairs.csv) · [Symmetry diagnostic](../reports/allowance_symmetry.csv) · [Decision](../reports/allowance_gate.csv)

## Reproduction

Use the [server environment](heldout-choice-replay.md#commands-on-the-research-server) and the [S32 inputs](placement-edit-results.md#reproduction). The first and third stages have no access to the evaluation references through their command interface. For a fresh private stage replace each `--published` by `--first` and follow that pilot with the same command without either flag. The last command regenerates the figure from public aggregates alone.

```bash
s=experiments/structure
"${cpu[@]}" "$s/compile_allowances.py" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_compiled_allowances.py" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/project_allowances.py" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_projected_allowances.py" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_compiled_allowances
```

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Compile | 1b31b5bb | 0c6681e5 | e0353a59 |
| Resize | e0f85b79 | 3360a8fb | 44d8c7fb |
| Project | 6905da26 | ad984251 | e624bf2a |
| Verify | d321df92 | 4bd322b0 | 307987fe |
