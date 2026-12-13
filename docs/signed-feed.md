# Can joint scoring of gather direction and amount improve free drawings?

Two [guided drawings](generated-context.md) with complete correspondence failed on both gather identity and amount. Replacing both from the reference before closure fixed all 16 violations. Here the network has to predict both from its own proposed seam addresses and image features. We fixed the decision criterion in the [daily record](../reports/daily/2026-12-13.md) before grading. A replacement has to improve verification both overall and on nonmodal gathers.

## What the head predicts

For a gather of ratio r, the removed fraction of the longer edge is 1 − 1/r. We attach a negative sign when the first edge supplies fabric and a positive sign for the second. The no-gather mass sits at zero. Zero instructs the current solver to use equality, so this experiment cannot explicitly represent small amounts of ease. Each side has 129 uniformly spaced values between 1 − 1/1.1 and 1 − 1/3. We distribute a training target linearly between adjacent values, clipping outside the range. A shared 392 → 96 → 64 → 131 network with SiLU activations reads each ordering of the two edges. Averaging their no-gather logits gives a symmetric score. The two directional logits and conditional amount distributions exchange sides when the input order reverses.

All three new fits use role cross entropy and conditional amount cross entropy on true gathers. The auxiliary loss has weight five.

* **Separate** scores the two central gaps of width 1 − 1/1.1 via squared donor probability error. It adds the integrated squared conditional CDF error only on the true donor side of a gather.
* **Coupled** assembles the unconditional distribution on all 259 signed points. It sums squared differences between predicted and target cumulative probabilities at each interval, weighted by interval width. Errors in donor probability now influence the tails.
* **Measured** uses the same coupled score with labels inferred from lengths. It tests the supervision source.

The first two use program labels. All three take the most probable role and, for a predicted donor, its conditional median. Thus the coupled score affects training only. The historical **Prior** uses the frozen independent relation predictor. The controlled loss comparison is Coupled versus Separate.

## Information and accounting

The frozen encoder processes the training image with the training action sequence for 10,000 designs. Each fit uses seed 1212, identical initialization and batch orders, 18 epochs of 313 updates, AdamW with learning rate 0.003 annealed to 0.0003 and gradient norm capped at one. The [training table](../reports/signed_feed_fit.csv) gives epoch means scaled by a million. Among 301,662 seams per epoch, program supervision labels 55,096 gathers and length inference labels 56,552. The latter has 24 ratios above three.

At inference each method reads the image and the same generated path. The fixed [Late geometry policy](panel-vectors.md) uses the new declarations during closure and projection under the existing 10 mm budget. We check equality of the unconstrained drawing and vector predictions. Identical declarations on a path share the same solve. Plain includes all 500 development designs. Open is a separate path comparison restricted to the previously defined 93 unseen nonmodal designs. Only cohort membership selects additional runs. No validation reference chooses a declaration or path. The two previously complete Open drawings form a fixed diagnostic within the 93. Their results cannot establish performance on unseen designs.

[Scores](../reports/signed_feed_500.csv) contain two evaluations. Each arm gets its own initial matching and independent reassessment after solving. The pinned columns also check the same reference seam operations at the original Prior addresses against each arm's final coordinates. These counts include partial matches. A useful gather has the correct donor and passes the independent 3 mm test. A nonmodal gather has a reference ratio differing from 1.1 by more than 0.000001. The [stage table](../reports/signed_feed_stages.csv) restricts the diagnosis to designs initially complete under Prior. It counts exact roles, then correct roles with all gathers in tolerance, then the subset satisfying every pinned operation. Verification is reported independently. A donor-correct violation can also reflect solver or geometry limits.

The [paired table](../reports/signed_feed_pairs.csv) reports mean per-design differences and percentile intervals from 10,000 paired resamples. Values are multiplied by one million. For count metrics this scales differences in counts per design. Sign tests condition on non-ties. The intervals omit seed variability and repeated development choices.

## Development results

All 500 inputs count, including 15 rejections under each Plain variant. The last column counts violations on the same 8,983 Prior seam matches across designs.

| Head | Complete | T2 | Verified | Exact and verified | IoU | Stitch F1 | Pinned violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior | 181 | 171 | 110 | 77 | .701093 | .712193 | 1,039 |
| Separate | 183 | 179 | 111 | 78 | .701204 | .712701 | 978 |
| Coupled | 181 | 177 | 110 | 77 | .700860 | .712780 | 986 |
| Measured | 180 | 171 | 106 | 73 | .702345 | .712264 | 1,027 |

Coupled repaired 117 pinned violations and introduced 64. Its mean change relative to Prior was −0.106 violations per design (95% paired interval −0.178 to −0.040). Two new verified designs replaced two previous passes. Separate repaired 116 and introduced 55. It gained two verified designs and lost one, a change of 0.2 percentage points (interval −0.4 to 1.0). In the direct loss comparison, Coupled gained zero and lost one against Separate. The extra coupling has no demonstrated benefit for garment verification.

On the 303 nonmodal designs, both program-supervised heads verified the same single design, with an exact graph. Prior and Measured verified zero. The matching analysis narrows the bottleneck. On the 62 previously complete nonmodal drawings, Separate predicted every gather role correctly on 44 designs. Only one of those 44 met all gather tolerances. Coupled had 42 correct role sets and one success. The remaining violations require testing the predicted amount and attainable geometry separately.

On the 93 unseen nonmodal designs, Plain still produced zero complete matches. Open had two complete matches with every head. Both designs still failed on the same 16 of 58 pinned joins. The new heads missed 12 of 14 gathers, called two extra and exceeded tolerance on both correctly directed gathers. Prior missed ten, called two extra and exceeded tolerance on four correctly directed gathers. Across all 93 Open designs, Separate appears to reduce violations from 240 to 213 under its own correspondence. Holding addresses fixed yields 236. The two comparisons measure different sets of joins.

We retain Prior as the experimental reference and Separate as a candidate for replication. A one-design improvement on repeatedly inspected development data is too small to select a replacement. The 2,000-design test is still sealed.

## Reproduction

Continue from [generated context](generated-context.md#reproduction), retaining the same shell variables, archives, environment and single-threaded CPU math libraries. Set F to a new directory under the personal home folder. The pilot contains the union of the first eight Plain ranks and first eight Open ranks. The full pass verifies identical records on those ranks. Keep inputs, checkpoints, generated drawings and case logs private on the server.

```bash
set -e
mkdir -p "$F"
"${py[@]}" scripts/train_signed_feed.py "${args[@]}" "$F/small" --small
"${py[@]}" scripts/train_signed_feed.py "${args[@]}" "$F/full"
for flag in --first ""; do
  "${py[@]}" scripts/draw_signed_feed.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$P" "$H/draw" "$B/guided" "$B/late" "$F/draw" --workers 3 $flag
  "${py[@]}" scripts/grade_signed_feed.py "$PAIR" "$REF" "$F/draw" "$B/structure" "$H/grade" "$B/late" "$F/grade" --workers 4 $flag
done
"${py[@]}" scripts/audit_signed_feed.py "$F/full" "$F/draw" "$F/grade" "$F/audit"
python -B -m pytest -q -p no:cacheprovider tests/test_signed_feed.py tests/test_signed_tables.py
```

## Which predicted amounts can the solver rescue?

We held fixed the 62 nonmodal designs with complete Prior matching and selected the 44 with correct Separate roles at every original address. Of these, 43 had at least one gather outside tolerance. These 43 form the failure analysis, with the remaining success retained in the [44-design check](../reports/signed_ratio_interventions.csv). The group was selected on a known failure. No recovery count estimates performance on the full distribution.

| Reference supplied on 43 failures | Fixed errors / 164 | All pinned pass | T2 | Verified | Exact and verified | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|
| None | 0 | 0 | 0 | 0 | 0 | .796719 |
| Final solve only | 109 | 25 | 25 | 21 | 16 | .797068 |
| Closure and solve | 161 | 41 | 40 | 34 | 26 | .796925 |
| Both, nearest grid value | 161 | 41 | 40 | 34 | 26 | .796910 |

At fixed starting geometry, 21 designs recovered verification from a change to the requested ratios alone. Earlier substitution recovered those same 21 and 13 others. We replayed the same free vectors, stitch addresses, roles, directions and curvature controls. The two-pass closure changed the starting coordinates. The largest per-design L1 vertex change due to closure averaged 18.085 mm and exceeded 10 mm in 25 designs. The 10 mm solver bound applies from each new starting point. Thus the additional 13 recoveries do not demonstrate a better solver within a common total displacement budget.

Snapping reference fractions to the nearest of the head's 129 possible values changed no final pinned pass/fail decision and no garment verification outcome in the 44 cases. A finer grid cannot explain the gap to the supplied ratios in this group. Under early substitution 41 designs pass at all pinned addresses, 40 pass independent T2 and 34 survive the additional verification requirements. The shift in correspondence matters even when all original joins meet tolerance.

After the preceding commands, run the following on the server. The original training, validation and vector archives must match their recorded digests.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/intervene_signed_ratios.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$F/draw" "$F/grade" "$H/grade" "$PAIR" "$REF" "$F/ratios" $flag
done
python -B -m pytest -q -p no:cacheprovider tests/test_intervene_signed_ratios.py
```

## How much does the conditional amount depend on the image?

We ran the same frozen Separate head for each generated Plain sequence with the actual image and eight fixed training images drawn without replacement (NumPy seed 1212). For each edge pair and each possible donor we saved the conditional distribution over 129 fractions before looking at references. Image uses its own probabilities p. Mixture averages the eight substituted distributions to give q. Sharp normalizes p to the power 1.5. Contrast normalizes p to the power 1.5 divided by the square root of q. The contrast is inspired by [visual contrastive decoding](https://openaccess.thecvf.com/content/CVPR2024/papers/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.pdf). Here the contrast is between conditional amounts on the same generated actions. The substituted images need not depict the generated topology. The path itself still encodes evidence from the original image.

For each matched gather let D be the predicted donor arc length before rescaling or closure. We count a hit when D times absolute inverse-ratio error is at most 3 mm. We use the conditional median in all arms. The all and nonmodal rows in the [probe table](../reports/feed_image_probe.csv) use the reference donor even when predicted roles differ. The directed row below requires the predicted donor and reference to agree. We count only the eligible, matched subset on each design. This does not certify a whole garment.

| Distribution | Directed nonmodal hits / 756 | Mean error (mm) | All eligible requests hit / 181 | All requests hit on 43 failures |
|---|---:|---:|---:|---:|
| Image | 143 | 18.570 | 5 | 0 |
| Mixture | 83 | 32.336 | 3 | 0 |
| Sharp | 146 | 19.074 | 9 | 0 |
| Contrast | 136 | 19.456 | 7 | 0 |

Weighting each contributing design equally, Image gained 6.25 percentage points over Mixture in hit rate (95% paired interval 2.37 to 10.23). Contrast changed this rate by −0.57 points relative to Image (−3.92 to 2.72). The [paired table](../reports/feed_image_pairs.csv) uses 10,000 bootstrap draws per comparison. It reports differences scaled by a million, including errors in millimetres and negative log likelihood under linear interpolation of adjacent log probabilities. These intervals condition on the same eight substitutes and the original selected paths. We found evidence of image dependence and no reason to deploy this contrast.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/probe_feed_images.py "${args[@]}" "$F/full" "$P" "$F/draw" "$F/probe" $flag
done
"${py[@]}" scripts/score_feed_images.py "$F/probe" "$F/draw" "$F/grade" "$H/grade" "$H/draw" "$F/probe_score"
python -B -m unittest tests.test_feed_image_tables
```
