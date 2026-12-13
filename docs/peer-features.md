# Pooling directed endpoint features before predicting gather amounts

The [scalar exchange study](gather-peers.md) identified many gathers whose target lay outside the range of the available point predictions. On 353 of 711 correctly directed nonmodal matches, even an oracle using convex combinations of the old peer head's same-amount candidates could not get within 3 mm on the raw donor. We ask whether aggregating the features before predicting the scalar changes this outcome.

## Matched intervention

We reuse the autonomous image generator, drawings, predicted gather directions and 10 mm projection budget. A frozen affinity model supplies the same within-design weights as in the scalar experiment. Every full-run prediction must reproduce the complete original affinity matrix, including its generated slots and scores. For each directed pair of edges the trainable decoder maps 392 image-conditioned endpoint features to a 64-dimensional representation hᵢ with a SiLU layer. It concatenates hᵢ and context cᵢ, then uses a 32-unit SiLU layer and a bounded sigmoid output to predict the inverse ratio.

* Single uses cᵢ = hᵢ.
* Peers uses cᵢ = ∑ⱼ wᵢⱼ hⱼ / ∑ⱼ wᵢⱼ.
* Shuffled uses the same expression with a simultaneous permutation of rows and columns within each design. Seed 1212 plus the epoch controls training permutations. At inference we add the one-based design index instead.

The three arms share initialization, parameter counts, update order, data and smooth L1 loss on inverse ratio with transition 0.02. The metric receives no gradients. The program supplies directed slots only during training. All three arms use the same frozen projected image representation, 10,000 training designs and 18 epochs. The final checkpoint is fixed. The extra capacity relative to the previous scalar head motivates the single and shuffled controls. The new head can leave the range of the old point predictions.

## Recovering requests outside the old range

Hits use raw donor length times absolute inverse-ratio error at most 3 mm. Final passes use the reference relation on the projected donor and receiver. The [range table](../reports/peer_features_ranges_500.csv) uses the old reference addresses. The solver never sees the evaluator's grouping.

| Method | Hits on 711 | Passes on 711 | Hits outside 353 | Passes outside 353 | Hits outside all candidates 191 |
|---|---:|---:|---:|---:|---:|
| Previous scalar exchange | 121 | 105 | 4 | 4 | 0 |
| Single | 125 | 115 | 17 | 18 | 6 |
| Shuffled | 132 | 113 | 15 | 13 | 5 |
| Peers | 126 | 97 | 8 | 7 | 4 |

The 191 cases form a subset of the 353. On those 191, even unrestricted convex mixing of *all* old candidate scalars for that garment cannot hit. The old learned model can hit four of the 353 because its soft association can mix in other amounts. This comparison conditions on earlier failures. It must be read alongside performance on the other 358 matches.

Relative to single on the 711, peers gains 45 raw hits and loses 44. Its final passes gain 24 and lose 42. Mean request error falls by 0.680 mm (95% design bootstrap interval for the reduction 0.134 to 1.237). Its error differs from shuffled by only −0.007 mm (−0.617 to 0.576). On the 353, peers gains five hits and loses 14 against single, then gains three passes and loses 14 after projection. [Paired intervals](../reports/peer_features_ranges_paired_500.csv) use 10,000 design resamples and retain seam weighting. Proportions are in parts per million and lengths in micrometres.

## How much information comes from the image?

First, we retain each generated action sequence and its predicted gather slots and directions, replace the input image with the preceding development image cyclically, then recompute endpoint states, affinity scores and amounts. We measure requests only. In the range table −1 marks a projection that was never run. On all 711 targets the peer model's mean error rises from 18.809 to 34.362 mm. Hits fall from 126 to 83. On the 353 previously unreachable targets, mean error rises from 30.236 to 45.093 mm even as hits increase from eight to 26. A selected failure subset and a hard threshold can give a different ordering from mean error.

Second, we limit the exchange to identical *generated* action sequences and identical predicted gather slots and directions. Of 349 drawings with predicted gathers, 115 belong to 37 repeated groups. Neither the numeric predictions nor the original panel coordinates enter the grouping key. We exchange whole prediction vectors within each group. Every target keeps its own raw donor length and reference request. We use the exact mean under permutation, including identity, and 10,000 random permutations for the two-sided deviation test. Images can remain correlated with other design attributes. This diagnostic cannot establish unique recovery from an image.

On 217 nonmodal targets from 59 designs with 83 possible source designs in 30 groups, the [exchange results](../reports/peer_features_exchange_500.csv) give 19.419 mm aligned error versus 25.565 mm expected after exchange for peers (p = .0025). It hits 37 requests versus an expectation of 38.767 (p = .882). Single and shuffled also show lower aligned mean errors, with no reliable gain in 3 mm hits. The numerical image signal persists when predicted topology and directed roles are fixed. Precision remains unresolved.

## Whole-design checks

Each policy starts from the same 498 parsed drawings with 8,947 independently matched seams. The other two generations remain failures in the 500-design denominator. Among 167 complete initial correspondences, 57 contain a nonmodal gather. Only 21 of the 57 admit all reference instructions in the movement family. Joint counts additionally require all model predictions to be satisfied. These counts are a privileged diagnostic.

| Policy | Matched violations | T2 | Verified | Joint on 57 | IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal | 1,473 | 138 | 79 | 0 | .71733 | .70915 | 17.908 |
| Predicted types and fixed 1.10 | 1,385 | 158 | 102 | 0 | .71786 | .70886 | 17.854 |
| Previous independent | 1,317 | 158 | 102 | 1 | .72022 | .70593 | 17.799 |
| Single | 1,283 | 159 | 102 | 2 | .72037 | .70406 | 17.791 |
| Shuffled | 1,291 | 159 | 103 | 2 | .72044 | .70226 | 17.778 |
| Peers | 1,309 | 159 | 103 | 1 | .72038 | .70668 | 17.784 |

The [complete results](../reports/peer_features_500.csv) and [paired comparisons](../reports/peer_features_paired_500.csv) show that peers gains one verification and loses none against single. Shuffled verifies exactly the same 103 cases as peers. The two heads also have identical T2 passes. Single gains one T2 pass and loses another relative to peers. On the 111 training-unseen contour structures the three new methods verify four designs each and none has an exactly recovered verified structure. Scalar, single and peer-exchange methods therefore remain difficult to distinguish at the garment level on this split.

## A permutation that preserves the important pairs

One design accounts for the extra verification over the previous independent policy. It has four correctly directed gathers. The two equal-amount pairs occupy slots (0, 2) and (1, 3) among these four. Their reference ratios are 1.252 and 1.186 respectively. Learned pair weights are .924 and .924 to three decimals. All four cross-pair weights are below .003. The sampled permutation [1, 0, 3, 2] exchanges the pairs while preserving membership. This is a control limitation. It does not imply that the continuous weights are identical. The case passes the stability and cut checks, but its full contour structure differs from the reference.

The single head misses one reference gather at 3.044 mm. The maximum reference residual on the four gathers is 2.985 mm for the shuffled model and 1.975 mm for peers. In a different design, the single model passes T2 but fails the cut check. These two cases illustrate why we retain separate reference, cut and correspondence checks.

The [shuffle audit](../reports/peer_features_shuffle_500.csv) compares each matrix with its recorded permutation. Among 349 designs with at least one predicted gather, 153 retain the pattern of scores above 0.5 and 90 retain the exact matrix. Among 263 designs with at least three proposals the respective counts are 67 and four. Thresholding describes the control here. The model uses continuous weights.

We performed a [post hoc intervention](../reports/peer_features_permutations_500.csv) on the newly verified design, keeping each trained model, endpoint features, slot ordering and solver fixed. We separately evaluated every simultaneous permutation of rows and columns of the affinity matrix. We also turned off exchange by returning the node's own features as context. Both models reproduce the original scores at their installed permutation.

| Trained head | Self context | Membership preserved | Membership broken |
|---|---:|---:|---:|
| Peers | 0 / 1 | 8 / 8 | 0 / 16 |
| Shuffled | 1 / 1 | 8 / 8 | 16 / 16 |

Entries count verified outcomes on the **same garment**. For peers, disrupting the associations yields 32 violations summed across 16 orders. The shuffled head succeeds even without exchange. The peer head relies on association in this example, but another fitted head can solve it without the pairing. The study selects the example after observing its success. All permutations concern one input.

## Decision

Retain the previous single-drawing baseline for the main comparison. The one additional verification is useful for understanding a mechanism. It is insufficient to select a new model, especially given the nearly identical aggregate performance of shuffled contexts and the single head's lower violation count.

The next test should separate the visual input from the representation produced by the action decoder. [DressWild, Section 3.3](https://arxiv.org/html/2602.16502v1) uses complementary pose, canonical and original-image reconstruction features. Here a controlled, cheaper test is possible with already archived image representations. Compare endpoint features with and without a direct path from the projected image, then test complementary cell features from the same render. Include a shifted-image control and condition analysis on identical generated structures. Require improvements over matched controls on absolute errors, hits and whole-design verification. Keep the 2,000-design evaluation sealed.

## Reproduction

Use the private paths from the [peer study](gather-peers.md) including J for the original heads, and B, G, Q, PAIR, REF, args and py from the receiver run. Use a fresh F under the home directory. Each small head uses the corresponding small frozen metric. The independent drawing is the original full generator's output for both scales. The full run checks the original graph on all 500 designs.

```bash
set -e
F="$J/features"
for m in small full; do
  flags=()
  if test "$m" = small; then flags=(--small); fi
  "${py[@]}" scripts/train_peer_features.py "${args[@]}" "$J/$m/fit" "$F/$m/fit" "${flags[@]}"
  for flag in --first ""; do
    if test "$m" = small && test -z "$flag"; then continue; fi
    "${py[@]}" scripts/predict_peer_features.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$B" "$J/$m/fit" "$F/$m/fit" "$F/$m/pred" --workers 2 $flag
    "${py[@]}" scripts/grade_peer_features.py "$PAIR" "$REF" "$B" "$G" "$J/full/draw" "$F/$m/pred" "$F/$m/grade" --workers 3 $flag
  done
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_peer_features.py "$B" "$G" "$J/full/draw" "$J/audit" "$F/full/pred" "$F/audit" $flag
  "${py[@]}" scripts/exchange_peer_features.py "$Q/full/decode/blind" "$B" "$G" "$F/full/pred" "$F/audit" "$F/exchange" $flag
done
"${py[@]}" scripts/permute_peer_features.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$J/full/fit" "$F/full/fit" "$B" "$G" "$F/full/pred" "$F/full/grade" "$PAIR" "$REF" "$F/permutations"
```

The [direct image test](image-amount.md) changes only the additional visual input while retaining each recipient's original generated endpoint states.
