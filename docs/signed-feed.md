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
