# Joint prediction of gather amounts within one garment

After [closure-preserving transport](gather-span.md), only two of 58 complete nonmodal designs admitted all reference and predicted constraints simultaneously. Correcting only the amounts on gathers with the right direction and type raised that count to 14. We separate the choice of amount from the solver's choice within its tolerance.

## Can the image model share evidence across seams?

In 10,000 training designs, 7,089 have gathers. Of those, 4,946 have more than one distinct amount. For 50,958 of 55,096 gathers there is another gather with the same amount in that design. Here we compare the program's inverse ratios within 10⁻⁶. Among 285,237 unordered within-design pairs, 104,575 agree. A global average can therefore combine different requests. A numeric match also need not identify a shared parameter of the drafting program.

[Intent2CAD](https://arxiv.org/html/2611.03449v1) studies reusable variables and derived relations in executable CAD code, checking reconstruction and editing. Our grouping label is weaker. The model estimates statistical similarity from endpoint features and outputs one explicit directed ratio per predicted gather. It does not infer that future edits must keep those ratios tied.

For each directed gather i, a 64-unit SiLU layer reads the same 392-dimensional endpoint representation as [earlier contrast experiments](gather-contrast.md). It predicts an inverse ratio uᵢ in the allowed range and a 16-dimensional key kᵢ. Define wᵢᵢ = 1. Off-diagonal weights within a design are sigmoid(b − ‖kᵢ − kⱼ‖²) with learned b initialized to 2.5. We compare three separately trained models.

| Model | Inverse ratio passed to the solver |
|---|---|
| Single | uᵢ |
| Peers | ∑ⱼ wᵢⱼ uⱼ / ∑ⱼ wᵢⱼ |
| Shuffled | Same computation with rows and columns of w jointly permuted within the design, keeping u in place |

All models train the same auxiliary binary cross-entropy on the unshuffled pair scores. Its weight is 0.05. The main loss is smooth L1 on the final inverse ratio with transition 0.02. Peer gradients reach the metric from both terms. Single retains metric supervision without exchanging predictions. Shuffled controls for pooling and cannot change a two-node symmetric graph. The shuffle seed is 1212 plus the zero-based epoch during training and 1212 plus the one-based frozen row index at inference.

We match initial weights, training images, histories, optimizer, order and update counts. The training programs supply gather slots and directions. On the 500 development images we replay the autonomous vertex generator and require exact agreement with the archived geometry and roles before predicting amounts. Only predicted gather slots are visible to pooling. No reference label enters generation. This is an amount-head comparison on one seed, one frozen backbone and one solver family. The 2,000 primary prompts remain sealed.


### Development results

The [whole-design results](../reports/gather_peers_500.csv) use the original independent vertex drawing. Two generation failures remain in the denominator. Request hits use the raw donor D₀ and the declared inverse ratio u. A hit requires D₀ |u − û| ≤ 3 mm. After projection, passes require |D u − B| ≤ 3 mm for the actual donor D and receiver B. Both columns cover the fixed 711 correctly directed nonmodal matches, including incomplete garments. Equality predicts no amount. The last column counts complete nonmodal designs within the 10 mm family that can satisfy both the reference and predicted instruction sets. Only 21 of 57 can meet the reference alone. This is an evaluator-only feasibility test.

| Policy | Request hits | Passes after solve | All seam violations | T2 | Verified | Jointly feasible |
|---|---:|---:|---:|---:|---:|---:|
| Equal | — | 34 | 1,473 | 138 | 79 | 0 |
| Predicted roles with 1.10 | 16 | 32 | 1,385 | 158 | 102 | 0 |
| Previous independent | 122 | 96 | 1,317 | 158 | 102 | 1 |
| Single | 126 | 99 | 1,303 | 158 | 102 | 1 |
| Shuffled | 105 | 87 | 1,344 | 158 | 102 | 1 |
| Peers | 121 | 105 | 1,292 | 158 | 102 | 2 |

Peers improves the total over shuffled by 52 violations across 500 designs (paired mean −0.104 per design, 95% interval −0.172 to −0.036). It improves over single by 11, with an inconclusive interval (−0.022, −0.068 to +0.026). IoU and stitch F1 change by +.00023 and +.00096 against single, with both intervals including zero. All three new policies verify the same 102 designs and pass T2 on the same 158. None verifies a complete nonmodal design. Among the 111 training-unseen contour structures each verifies four. The [paired table](../reports/gather_peers_paired_500.csv) uses 10,000 design resamples. These are repeated exploratory comparisons on one split.

The [link diagnostic](../reports/gather_peers_links_500.csv) retains pairs for which both generated gathers have an external match and the right direction. The score is learned without reference access at inference. On 2,093 pairs (1,253 same amount), pooled AUROC is .990, compared with .648 after permuting the same score matrix and .823 using closeness of the previous independent point estimates. With at least three predicted gathers the figures are .990, .640 and .824. These numbers describe a selected subset and exclude false proposals, wrong directions and missing matches. They do not establish recovery of the true grading parameters or reliable absolute amounts.

### What can reweighting recover?

The [within-design check](../reports/gather_peers_mixed_500.csv) computes an AUROC for each design with both positive and negative pairs and averages those scores equally. Of 196 designs with an evaluable pair, 72 have both labels. Mean AUROC on those 72 is .998 for the learned score, .541 for the permuted score and .821 for the point-gap baseline. Among the 111 training-unseen structures, 38 contribute pairs, 19 have both labels and the pooled AUROC over 492 pairs is .969. This test addresses the possibility that learning only a garment-level prevalence suffices. It still conditions on correctly matched proposals.

We replay the peer model with its trained weights fixed, verify every recorded score and prediction, and read the point values before exchange. On a raw donor of length D the accepted inverse ratios lie in [u − 3/D, u + 3/D]. Every normalized nonnegative combination of the candidate values lies between their minimum and maximum. Clamping the true u to this interval gives the best possible request for that seam. This bound grants the scorer access to the true value, the correct direction and independent choices of weights per seam. It need not be realizable by a symmetric network.

| Source of candidate values | No pooling | Mean of true peers | Best convex combination of true peers | Best using all proposals |
|---|---:|---:|---:|---:|
| Single | 126 | 127 | 202 | 371 |
| Peers before exchange | 100 | 106 | 358 | 520 |

The [hull table](../reports/gather_peers_hull_500.csv) includes each target itself in both candidate sets. The equal-value pool includes only other confirmed matches within the training tolerance, while the unrestricted pool includes even unmatched predicted gathers. Of 711 nonmodal targets, 603 have at least one confirmed peer. Of these 603, 348 are attainable from the peer head's unpooled values within that group. For the other 255, every proposal in the group is on the same side of the tolerance interval. Including the 108 singletons, 353 targets remain unreachable with perfect same-value pooling. Even unrestricted pooling leaves 191 out of reach. These limits hold only for the given frozen candidates and raw donor lengths.

On the same peer weights, bypassing exchange hits 100 requests, applying the learned exchange hits 121 and permuting the weights at inference hits 125. Mean absolute request errors are 23.165, 19.413 and 21.773 mm respectively. The learned exchange gains 66 hits and loses 45 against bypass. The 95% design bootstrap interval for the net proportion spans −1.37 to +7.69 percentage points. The end-to-end shuffled training arm above is a separate control with different learned values. The high link ranking does not establish an advantage in the final amount.

## Do choices inside the predicted tolerance matter?

A separate experiment reuses the transported drawings and the archived independent head. It keeps every predicted instruction unchanged. We intervene only if the original projection passes every predicted constraint and there is at least one predicted gather. Other outputs remain identical. Eligibility is decided without reference information. Every alternative restarts from the same raw drawing. We reuse the same order of constraints and 10 mm movement limit.

* **Center** uses the previous projection, targeting zero gather residual and a 2.99 mm margin for equality.
* **Margin** uses a 2.99 mm tolerance on all predictions in the motion-penalized solver.
* **Shorter** and **longer** attempt to move the internal receiver target in the same direction across all predicted gathers. For donor arc length D and chord L1 span L, use Dₘₐₓ = D (1 + 20/L). Each endpoint can move by at most 10 mm and a sewn chord retains its direction under uniform scaling. The chord span can grow by at most 20 mm, so this bounds the new arc length. The internal inverse ratio changes by ±2.99/Dₘₐₓ, clipped away from extreme values. Degenerate spans are left unchanged. At any permitted donor length the two receiver requests differ by at most 2.99 mm.

The last bound applies to the targets. Residual solver error can still violate the original instruction. We recheck every original prediction on the candidate and fall back to center on any miss or solve failure. The scorer checks the actual curve lengths and cut geometry again with independent references. The two previously identified joint witnesses are diagnostic only. We never choose a policy by inspecting reference performance per garment.

The [band results](../reports/gather_band_500.csv) cover 500 designs including 134 eligible for intervention. The shorter alternative falls back four times. Margin and longer have no fallback. All three alternatives fit the same original predicted tolerance on eligible cases.

| Policy | Total violations | T2 | Verified | Reference violations on both witnesses combined |
|---|---:|---:|---:|---:|
| Center | 1,300 | 159 | 102 | 4 |
| Margin | 1,308 | 156 | 99 | 10 |
| Shorter | 1,331 | 141 | 86 | 3 |
| Longer | 1,304 | 159 | 102 | 9 |

The two individual error counts are (3, 1) for center, (3, 7) for margin, (2, 1) for shorter and (3, 6) for longer. No tested policy verifies either witness. The shorter variant loses 16 verified garments and gains none against center. Such a loss is possible even though all original predicted constraints remain satisfied. See the [per-design contrasts](../reports/gather_band_paired_500.csv). The joint witness is a privileged solution. These uniform alternatives neither exhaust the feasible set nor identify an image-conditioned direction that selects a correct solution.

## Decision

Retain the original independent model for now. Pooling improves total violations against shuffled training, but its advantage over the matched individual predictor remains uncertain. Neither reweighting fixed scalar proposals nor moving every gather in the same direction addresses the observed failures.

The next comparison should pool endpoint **features before predicting a value**. A shared decoder can then regress an amount outside the convex hull of its point predictions. Compare it with the same decoder using only its own features and a permuted-context control. Freeze link weights, report whether the decoder recovers requests outside the old hull, and check both gains and new errors on all 500. Keep the procedure blind to which requests the analyst has classified as unreachable. If the joint decoder only improves link agreement, investigate the image evidence available to all nodes of a group before increasing model complexity.

## Reproduction

Use the private environment, original drawings B, original grade G, paired paths and transported archive S from the [closure study](gather-span.md). Use fresh directories below the account home. Small runs train on 128 designs for two epochs and exercise eight development inputs. Full runs train on 10,000 designs for 18 epochs, then check the same eight cases before scoring all 500. All outputs remain under the private account.

```bash
set -e
J="$Rcv/peers"
for m in small full; do
  flags=()
  if test "$m" = small; then flags=(--small); fi
  "${py[@]}" scripts/train_gather_peers.py "${args[@]}" "$J/$m/fit" "${flags[@]}"
  for flag in --first ""; do
    if test "$m" = small && test -z "$flag"; then continue; fi
    "${py[@]}" scripts/predict_gather_peers.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$B" "$J/$m/fit" "$J/$m/draw" --workers 2 $flag
    "${py[@]}" scripts/grade_gather_peers.py "$PAIR" "$REF" "$B" "$G" "$J/$m/draw" "$J/$m/grade" --workers 3 $flag
  done
done
for flag in --first ""; do
  "${py[@]}" scripts/predict_gather_band.py "$B" "$S/transfer" "$J/band" $flag
  "${py[@]}" scripts/grade_gather_band.py "$PAIR" "$REF" "$B" "$S/transfer" "$S/verification" "$J/band" "$J/check" --workers 2 $flag
  "${py[@]}" scripts/audit_gather_peers.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$B" "$G" "$J/full/fit" "$J/full/draw" "$J/full/grade" "$J/audit" $flag
done
```

The [feature pooling experiment](peer-features.md) tests this decision, exchanges predictions within identical generated structures, and checks whether shuffling actually changed the relevant pairs.
