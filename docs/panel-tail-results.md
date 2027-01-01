# S507. Panel loss weighting changes which instructions survive

## What the model can express

The motivation in the [frozen protocol](panel-tail-training.md) cited 38 of the 42 discrete targets. That is the earlier [Port alphabet](port-capacity.md) in a comparison covering two generators. The appropriate figure for the present mask and pair vocabulary is **40 of 42** preserving all free edges and **42 of 42** preserving signed sewing order. This correction affects the starting interpretation only. We retained the protocol file for replay, the same 111 and 42 development subsets and the original decision rule.

Independent [exhaustive search](ordered-dictionary-results.md) supplies these ceilings. Every reference-assisted column can choose its own witness. Complete requires all training median amounts to agree within 3 mm on one common correspondence. The following table uses the same discrete vocabulary in all columns.

| Development set | Designs | Exact contour possible | Signed order possible | All donors possible | Complete possible |
|---|---:|---:|---:|---:|---:|
| All | 500 | 496 | 499 | 493 | 180 |
| Unfamiliar contour | 111 | 107 | 110 | 105 | 17 |
| New panel multigraph | 42 | 40 | 42 | 39 | 3 |

Height recovered only four exact contours and six signed orders on the 42 from images. Neither count includes a free choice of generator outputs. This separates a substantial structural prediction error from the independent limitation of the numerical vocabulary.

## Training intervention

Each mask and each group of stitches between a pair of panels has its own categorical target. We kept all 277 classifications per image. An absent target retains its original loss. The remaining 109,440 mask terms and 181,942 bundle terms across 10,000 designs receive panel weights. A mask or self-connection contributes only to its panel. Other bundles contribute half to each side. For each garment with n present panels we average the ordinary sum with n times the mean of the largest ceil(n/4) panel sums. A high-degree panel can therefore receive more weight. No validation geometry enters the loss.

The Permuted arm moves 165,472 bundle contributions on 9,413 images without changing the true training labels or the number of incident contributions at any panel. We retain the other 587 examples. Both runs start from the original Height initialization, retain the exact batch order and feature normalization, and use the same optimizer, clipping and 18-epoch schedule. The original Height fit is reused. The first batch of each new fit checks that summing the unweighted terms reproduces the original implementation's training loss with the same dropout mask. This is a software check on that batch. Each model produces one image-only output with the original exact cover decoder and no additional panel constraints.

## Results and decision

| Set | Arm | Signed | Exact contour | Directed | Complete |
|---|---|---:|---:|---:|---:|
| 500 | Height | 323 | 195 | 201 | 119 |
| 500 | Incident | 325 | 195 | 202 | 120 |
| 500 | Permuted | 321 | 202 | 207 | 119 |
| 111 | Height | 32 | 9 | 10 | 5 |
| 111 | Incident | 36 | 9 | 9 | 4 |
| 111 | Permuted | 32 | 10 | 10 | 4 |
| 42 | Height | 6 | 4 | 0 | 0 |
| 42 | Incident | 6 | 4 | 1 | 0 |
| 42 | Permuted | 4 | 2 | 0 | 0 |

All 1,500 outputs compiled. Exact includes the free boundary subdivisions. Signed checks sewing order and physical flips, ignoring free edges. Directed and Complete additionally check every operation, its donor and then its numerical value under a single signed correspondence. The contour checks here use discrete edges. None checks the continuous shape.

There were nine signed gains and five losses against Height on the 111. The estimated difference of 3.60 percentage points has a paired contour bootstrap interval of −2.70 to 9.91 points. Against Permuted, the counts and interval are the same. On the 42, two gains offset two losses against Height. Among the 111, one complete gain came from recovering sewing order. Of two previously complete designs lost, one lost sewing order and one kept the order but changed operation type. The latter matters even among the 27 designs for which both arms got the signed structure right. No new amount-only failure explains the decline on this subset.

The [decision rule](../reports/panel_tail_gate.csv) failed on new multigraphs and on complete programs for unfamiliar contours. Stop this objective before training more seeds. The result leaves open whether the predicted structure could improve with a different representation. A useful next check is whether anonymous addresses retain every instruction on larger and unfamiliar panels [when provided with the target](packed-seam-queries.md).

[Absolute counts](../reports/panel_tail_scores.csv), [paired changes](../reports/panel_tail_pairs.csv), [first failed requirement](../reports/panel_tail_events.csv), [vocabulary ceilings](../reports/typed_vocabulary_limit.csv).

## Replay

Use the [private research environment](sewn-spacing-replay.md) through the definition of `vectors`. An empty fit directory needs the two-epoch 128-design pilot and the input archives from Height. Run each command without flags for the pilot, with only `--published` to check that pilot, then with only `--full` to prepare the full archive. The following commands verify the complete runs. Each training replay fits from scratch. Keep all images, models and per-design files on the research server.

```bash
views=("$v/features" "$HOME/sim_outputs/visual_a15c70a/features")
images=("$ft" "$data" "$serial" "$plain")
for arm in incident permuted; do
  "${cpu[@]}" -m experiments.structure.fit_panel_tail "${images[@]}" "$paired" "$star" "${views[@]}" "$arm" --full --published
done
incident=871d680782ba79069af8bb98f8ed3c971d0d899cc6851254241ebb7b19ef731c
permuted=2048ad53b8a96565c77cbcb042c7ffdf2a8f6ab641dd561a0eb997f228b69d2b
receipt=dde3cfd532d37c93ded70af7a1f991f1c8719fdb4f84d50ff4768fa1e5e6d188
"${cpu[@]}" -m experiments.structure.predict_panel_tail "${images[@]}" "$star" "${views[@]}" "$incident" "$permuted" --full --published
"${cpu[@]}" -m experiments.structure.grade_panel_tail "$star" "$paired" "$refs" "$receipt" --full --published
```

Grade receipt `9326b9024b7f316d1ec126ceb952b8a33af6f5046650d2039b5f0d83924cda83`.
