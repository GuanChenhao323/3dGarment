# Where do the seam length errors arise?

We followed the same 500 validation designs through three checks. We first compared the stored geometry with each original declaration. We then identified which of those declarations were implicated in errors on independently generated drawings. Finally, we tested a change to the predicted gathering amounts. We never changed a declaration to make a prediction pass. All results are exploratory and the 2,000-design confirmatory experiment remains sealed.

## Following the original addresses

The [frozen data card](data_card_freeze.md) documents the decision to carry declarations even when the program or stored geometry disagrees. The [trace](../scripts/trace_native_declarations.py) joins only the selected validation IDs to the original validation shards and reads the corresponding GarmentCodeData v2 specifications. It checks the order and addresses of both stitch edges after loading, reproduces each geometry string, maps safe panel names and verifies type, direction and rounded factor. The decoded violation indices, types and residuals rounded to micrometres must agree with the earlier [native check](panel-context.md). No geometric assignment is needed.

We apply the same harvested operation to the specification loaded with the project importer and to its full-precision shard counterpart. We also cross the two geometry representations (shard and decoded) with the two factor precisions (shard and three decimals). Equality uses absolute length difference. A gather divides the declared donor length by the declared ratio before comparing to the receiver. Ease allows the specified excess only on the declared side. Each count uses a strict greater-than test on the unrounded seam-line residual.

| Threshold | Spec | Shard | Only factor rounded | Only geometry encoded | Both | New / cleared vs spec | Designs over after decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 mm | 664 | 664 | 664 | 652 | 652 | 10 / 22 | 211 |
| 10 mm | 241 | 241 | 241 | 239 | 239 | 0 / 2 | 71 |
| 30 mm | 118 | 118 | 118 | 120 | 120 | 2 / 0 | 35 |

[Seam counts](../reports/declaration_stages.csv) use 14,266 stitches. [Design counts](../reports/declaration_designs.csv) flag any violation on a garment. The largest single stitched edge length change was 0.361283 mm from specification to shard and 1.037 mm from shard to decoded geometry. No address changed status through the first step or through rounding the factor at any tested threshold. Geometry encoding accounts for the observed status changes. This trace uses the same loader on the source specification and relies on an existing harvest. It cannot exclude systematic importer errors or prove the intent of the original designer.

Of 652 decoded violations at 3 mm, 264 have a program mismatch flag, 31 carry an uncertainty flag and 357 have neither. All 120 above 30 mm carry one of the flags. Flag precedence is mismatch then uncertainty. In the CSV, program_over counts violations with absolute recorded program mismatch above 3 mm and drift_over uses recorded drift above 0.5 mm. Those indicators may overlap.

## Which errors occur on generated drawings?

We restored the [Separate](signed-feed.md) solution for each generated image path. We retained its original independent correspondence and verified the transferred donor, type and amount at each address. The [seam table](../reports/program_error_seams.csv) uses only matched stitches. We classify violations by missing gather, extra gather, reversed donor, then amount. For a correctly oriented gather we check whether the final donor length D times the absolute difference in predicted and reference inverse ratios exceeds 3 mm. If so, even perfectly obeying that prediction at that D would violate the reference. Any remaining discrepancy goes in the closure column. This decomposition cannot exclude simultaneous solver and prediction errors.

| Set | Matched | Over 3 mm | Missing | Extra | Reversed | Amount | Remaining |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 9,015 | 969 | 196 | 152 | 17 | 604 | 0 |
| Pre-existing flag | 70 | 24 | 4 | 1 | 0 | 19 | 0 |
| Reference over 3 mm | 325 | 27 | 4 | 1 | 0 | 22 | 0 |
| Complete correspondence | 3,208 | 281 | 57 | 34 | 8 | 182 | 0 |

The subsets overlap. Of 183 designs with complete initial correspondence, [71 have violations](../reports/program_error_cases.csv) and 43 have only amount errors. None of the 281 offending seams carries either flag or violates the native threshold. This rules out a direct explanation through those particular reference violations. Whether the training labels affect learning indirectly remains open.

There are also 183 inputs with the exact target contour graph in the [panel audit](panel-context.md). Only 131 satisfy both conditions. Complete stitch correspondence need not recover every boundary edge. We keep the 15 rejected generations and all incomplete designs in the end-to-end comparison.

## How much does a shared quantile cover?

We reuse the conditional probabilities from the [image probe](signed-feed.md#how-much-does-the-conditional-amount-depend-on-the-image). We consider the median plus the 0.3, 0.7, 0.1 and 0.9 quantiles of the removed fraction. The common strategy uses one quantile across all predicted gathers. The shuffled control independently permutes the four alternatives at each predicted gather with seed 1212 plus its design rank. Mixture substitutes probabilities averaged over eight training images, retaining the original action path. Geometry picks the candidate with smallest sum of absolute seam-line discrepancies at the original unclosed lengths, using all predicted gathers and no reference.

The [fixed donor probe](../reports/feed_quantile_probe.csv) evaluates only matched gathers with correctly predicted direction using the original final donor length. All other matched errors remain failures. Of 183 complete designs, 80 have a correctly directed gather and 68 of these have no errors outside the evaluated subset. Counts below use the 80, covering 305 gathers. A pass requires every evaluated amount to fit and no remaining matched error elsewhere.

| Candidate group | Median | Geometry pick | Best per design | Best per seam |
|---|---:|---:|---:|---:|
| Common | 25 | 24 | 29 | 32 |
| Shuffled | 25 | 24 | 26 | 32 |
| Mixture | 24 | 24 | 24 | 24 |

The last two choices require references. The geometry pick increased the common strategy's errors from 182 to 209. This motivates an inference rule based on probability mass without geometric reranking.

## A common interval for predicted gathers

For gather i let Qᵢ be the predicted quantile function over removed fractions 1 − 1/r, and Dᵢ the unclosed predicted donor length. Given a latent uniform rank U shared across predicted gathers, we seek the widest interval (a,b] such that each Qᵢ spans at most 6/Dᵢ on it. The midpoint of each span gives error at most 3 mm for every rank in the interval at the fixed Dᵢ. Shared ranks impose perfect positive rank dependence. That assumption is deliberately strong. We also solve for an independent interval per seam (Individual).

The [algorithm](../scripts/draw_feed_interval.py) tries zero and all marginal CDF breakpoints below one as left endpoints. Moving a left endpoint down to the preceding breakpoint leaves the starting bins unchanged. For each start, each marginal supplies the last bin within its admissible span. The smallest upper CDF among them is the furthest feasible end. We break equal widths by distance of the interval centre to one half, then by the lower endpoint. This optimizes the specified surrogate exactly for the discrete distributions. Actual closure changes donor lengths. The assumed dependence and conditional probabilities can also be wrong.

Both variants reuse the original generated panels, stitches, roles, directions, unclosed vectors and curvature controls. Only predicted amounts may change. We perform closure and the final solve again for changed programs, then rematch independently. The 10 mm bound starts after each closure. The separate fixed-address audit always uses the same 9,015 initial Separate matches. There are 327 designs with predicted gathers, including 317 with multiple gathers. The two methods issue identical programs for 16 of the 327.

## Independent evaluation

| Method | Complete | Verified | Exact and verified | T2 | IoU | Pair F1 | Fixed errors | Fixed repairs / regressions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate median | 183 | 111 | 78 | 179 | .7012 | .7127 | 969 | 0 / 0 |
| Individual | 178 | 106 | 73 | 175 | .6986 | .7039 | 1,007 | 65 / 103 |
| Shared | 180 | 107 | 74 | 175 | .6993 | .7100 | 1,007 | 61 / 99 |

The [full results](../reports/feed_interval_500.csv) retain the 15 rejected generations. Individual and Shared gained zero verified designs and lost five and four respectively. All three methods verified the same count on unseen graphs (4/111) and nonmodal designs (1/303). [Paired comparisons](../reports/feed_interval_pairs.csv) resample designs 10,000 times, seed 1212. Verification changes were −1.0 and −0.8 percentage points with percentile intervals [−2.0, −0.2] and [−1.6, −0.2]. The corresponding two-sided sign tests give p = .0625 and .125. Only a handful of designs changed. These comparisons justify retaining the median under our decision rule. They give weak evidence about the population differences.

Individual appears to reduce errors from 969 to 933 if rematching is allowed, while the number of matches falls from 9,015 to 8,901. The fixed-address analysis reveals more regressions than repairs. This is why we keep both measures.

## Does donor motion explain the regressions?

The [motion audit](../reports/feed_interval_motion.csv) follows the same 879 correctly directed gathers in the original correspondence. Draft counts test the difference between predicted and reference inverse ratios times the unclosed predicted donor length. Realized substitutes the final donor length into that expression. Actual measures both final curves directly. The original 3 mm threshold stays fixed.

| Method | Draft | Realized | Actual | Draft errors on 760 nonmodal gathers |
|---|---:|---:|---:|---:|
| Median | 603 | 604 | 604 | 602 |
| Individual | 624 | 640 | 640 | 623 |
| Shared | 620 | 636 | 636 | 619 |

On the five lost designs for Individual and four for Shared, all offending correctly directed gathers had a 1.10 reference ratio and started at that median prediction. Each loss had one failure. The amount would have passed at the original draft length. After closure and projection the residuals ranged from 3.000945 to 3.098686 mm. The donor change alone flips the proxy at those addresses. Substituting the actual curves changes no additional verdict. This local explanation does not account for the larger nonmodal errors already present at the draft stage. We will keep the median and test the informativeness of the inputs before modifying the solver again.

## Relation to recent work

[PatternGSL](https://arxiv.org/html/2606.24564v1) represents explicit pairwise stitch correspondences. [SewFusion](https://arxiv.org/abs/2609.23548) separates discrete topology prediction from panel-level continuous generation. Our controlled comparison freezes both the proposed topology and the initial vectors to isolate the effect of choosing a directed material ratio before closure. These experiments evaluate that additional decision within one generator. They do not establish a performance difference against either published model.

## Reproduction

Continue from the [panel context commands](panel-context.md#reproduction) and [image substitution probe](signed-feed.md#how-much-does-the-conditional-amount-depend-on-the-image). Reuse the same frozen validation IDs and original server paths. Set Z to a fresh personal output directory. The source trace reads the three validation shards and the corresponding specification by image path. The scripts write no shared data. Keep per-design files private.

```bash
set -e
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/trace_native_declarations.py "$PAIR" "$REF" "$N/native" "$HOME/sim_outputs/shards_full/shards" "$Z/trace"
run_both scripts/attribute_program_errors.py "$PAIR" "$REF" "$Z/trace" "$F/draw" "$H/grade" "$F/grade" "$G/grade" "$Z/errors"
run_both scripts/probe_feed_quantiles.py "$F/probe" "$F/draw" "$F/grade" "$H/grade" "$H/draw" "$Z/errors" "$Z/quantiles"
run_both scripts/draw_feed_interval.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F/draw" "$F/probe" "$Z/draw" --workers 3
run_both scripts/grade_feed_interval.py "$PAIR" "$REF" "$Z/draw" "$F/draw" "$H/grade" "$F/grade" "$Z/grade" --workers 4
run_both scripts/trace_interval_motion.py "$Z/draw" "$Z/grade" "$H/draw" "$F/draw" "$H/grade" "$F/grade" "$Z/motion"
"${py[@]}" scripts/verify_declaration_trace.py "$N/native" "$Z/trace" "$Z/errors" "$Z/quantiles" "$Z/draw" "$Z/grade"
python -B -m pytest -q -p no:cacheprovider tests/test_feed_interval.py tests/test_declaration_tables.py
```
