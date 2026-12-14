# Does one latent choice help coordinate a whole sewing program?

The [structural audit](contour-audit.md) found 36 nonmodal designs where the original image model generated the exact signed graph and every structural correspondence specified the same declarations. Correcting only the amounts at correctly predicted donors led to 17 clean drawings. Correcting the remaining gather instructions as well led to 32. The original model had zero. This experiment asks whether predicting multiple decisions together helps when the declarations are hidden.

## A matched likelihood comparison

We freeze the existing image backbone, selected width-eight plan, donor features and raw edge vectors from the [role exchange](role-amount.md). The 388 development inputs are ranks 113–500. The original 17 empty beams remain failures for every policy. For each generated stitch the new model receives two 392-dimensional ordered views of the endpoints. A shared two-layer perceptron with 96 and 64 hidden units reads both orders. Their mean pooled over the garment predicts four mixture probabilities. Each component emits a no-gather score, a donor score for each side and 129 amount logits per side. Reversing the endpoint order exchanges the two donor distributions. We train on program declarations, use equality for ease in the predicted instructions and retain ease in the independent evaluator.

Let πₖ be the probability of component k for the garment and pᵢₖ the probability assigned to training instruction i by that component. The latter multiplies a three-way role probability by the conditional amount probability when a donor exists. The label is the nearest uniform bin of the removed fraction 1 − 1/r for r in [1.1, 3].

- Independent minimizes the negative log of ∏ᵢ ∑ₖ πₖ pᵢₖ.
- Shared minimizes the negative log of ∑ₖ πₖ ∏ᵢ pᵢₖ.

Each batch sums garment losses and divides by its total number of seams. We take the log-sum-exp in log space. Both fits use the same architecture, initialization, training order, AdamW updates, gradient clipping at 1 and cosine decay from 0.003 to 0.0003. Seed 1212, two pilot epochs on 128 images, then 18 fresh epochs on 10,000 training inputs with 301,662 seams including 55,096 gathers per epoch. The likelihood objectives differ, so the two training losses do not constitute a quality comparison.

## Frozen decisions

The [registration](../reports/daily/2026-12-14.md) compares Shared selecting the most probable component once per design against Independent decoding each seam from its marginal. For a marginal, first choose the most probable role. Then mix the conditional amount distributions weighted by both the component probability and its probability of that role. Decode the conditional median at the selected side. We also exchange the decision rules. The independent model can choose one component and the shared model can emit marginals. No prediction uses target correspondence. Unchanged instructions reuse the same drawing and solve.

The [blind generator](../scripts/draw_garment_modes.py) checks the predicted vectors against the archive and applies the new rules before closure and at final projection. The 10 mm per-vertex L1 cap applies only to projection from each policy's own closed geometry. The [independent grader](../scripts/grade_garment_modes.py) establishes correspondence on each initial drawing, checks directed residuals above 3 mm and independently rematches after solving. Verification requires a complete nonempty initial bijection, no directed or cutting failure, a stable successful rematch and T2. Paired T2 alone requires a match and checks all generated seams, using equality at missing correspondences. Partial matching can pass T2.

The retention criterion requires Shared to verify more designs than Independent and the original learned policy both overall and on designs containing a gather ratio differing from 1.1 by over 0.000001. These repeated single-seed development comparisons do not use the 2,000 reserved inputs. The feature extractor and action plan are shared. No contrast here measures the benefit of generating the topology jointly with the rules.

## Results on all 388 inputs

All policies solved 371 inputs, with no additional rejection or solver failure. The common plan recovered 112 exact signed graphs. Strict counts T2 passes with complete initial correspondence. Exact verified adds an exact signed graph to verification.

| Policy | Complete | T2 | Strict | Verified | Exact verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original learned |120|126|77|75|50|.6648|.6713|
| Equal |122|188|63|61|34|.6528|.6650|
| Table |117|138|75|74|50|.6590|.6641|
| Independent |120|126|75|74|50|.6643|.6726|
| Shared |119|138|77|75|51|.6634|.6644|
| Independent with one component |119|127|75|74|50|.6643|.6717|
| Shared with marginal decoding |120|129|76|75|51|.6645|.6697|

[Full scores](../reports/garment_modes_scores.csv) show a failure of the retention criterion. Shared verifies zero of 238 designs with nonmodal gathers. Independent verifies one and Original verifies two. Each verifies just one of 76 previously unseen plans. Shared gains three verified designs and loses two against Independent, a difference of 0.26 percentage points (paired 95% interval −0.77 to 1.55). Its T2 result gains 14 and loses two (3.09 points, 1.29 to 5.15).

Against Original, Shared gains and loses three verified designs. The [partition by initial correspondence](../reports/garment_modes_partition.csv) explains where the T2 counts diverge. Among 117 jointly complete cases both pass 77, with four changes each way. Among 249 jointly incomplete cases Shared gains 12 with no losses. The five complete for only one method and 17 rejections contribute no passes. These groups depend on the drawings. They describe which cases changed without identifying the cause.

![Paired passes and proposal coverage](../paper/garment_modes.svg)

The [matched seam audit](../reports/garment_modes_moves.csv) records 55 repairs and 48 newly failing seams on the 5,752 common addresses. Another 455 addresses disappear and 380 appear, including 114 and 98 failures respectively. We therefore also score a fixed set of addresses.

## How much can the four proposals recover?

The [component counts](../reports/garment_modes_gates.csv) distinguish how often a component wins from the variety of instructions emitted. Independent chooses its four components 1, 9, 12 and 349 times. Shared chooses them 6, 57, 97 and 211 times. Mean maximum prior drops from .853 to .530. Across 371 valid plans, the sum of the number of distinct instruction lists per plan rises from 1,237 to 1,263. Plans with at least two lists fall from 311 to 303. A broader distribution of winning components alone gives little information about useful coverage. This check draws on the discussion of mixture collapse by [Makansi et al.](https://openaccess.thecvf.com/content_CVPR_2019/papers/Makansi_Overcoming_Limitations_of_Mixture_Density_Networks_A_Sampling_and_Fitting_CVPR_2019_paper.pdf) and sequential diverse proposals in [ModeSeq](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_ModeSeq_Taming_Sparse_Multimodal_Motion_Prediction_with_Sequential_Mode_Modeling_CVPR_2025_paper.pdf). We did not implement either training scheme.

### Pinning correspondence

We fix the [6,207 original matches](../reports/garment_modes_fixed.csv) across 367 designs, including partial matches. A raw gather request must identify the donor and satisfy D |1/p − 1/t| ≤ 3 mm for original donor length D, predicted ratio p and reference ratio t. For a plain or ease declaration, a raw hit requires no gather. After projection we measure the directed length residual against the reference, including ease.

| Policy | Raw hits | Projected hits | Correct donor on 648 nonmodal gathers | Raw hits on 648 | Projected hits on 648 |
|---|---:|---:|---:|---:|---:|
| Original |5525|5528|480|86|89|
| Independent |5501|5517|479|73|83|
| Shared |5543|5551|378|63|70|

Shared repairs 78 and introduces 55 errors on the pinned set. Its net gain hides a decline on the 648 nonmodal gathers across 154 designs. With the reference available for selection, the [raw request ceiling](../reports/garment_modes_capacity.csv) on those gathers is 209 for Shared when choosing one component per garment and 226 when choosing separately for each seam. Independent reaches 166 and 183.

### Can selection alone fix the unambiguous cases?

On the [36 structurally unambiguous designs](../reports/garment_modes_invariant.csv), choosing the Shared component with the fewest errors per design reduces the total from Original's 237 to 193. Neither fit offers a single component meeting every directed requirement for any of the 36 designs.

We evaluate the four already solved drawings at 988 fixed instructions. Of these, 257 are nonmodal gathers. Maximizing each metric separately, one Shared component per design covers 237 of 257 donors and all donors on 26 designs. It covers 74 projected lengths within 3 mm and all such lengths on zero designs. Taking the best available result at each seam raises these counts to 239 donors and 81 lengths, still zero designs with every length correct. Independent goes from 64 to 72 lengths and from zero to one design. These [local ceilings](../reports/garment_modes_ceiling.csv) use the reference and can mix geometrically incompatible results. They bound selection among stored outcomes only. Reclosing a new combination can change all lengths.

## Extra inference with an independent scorer

We replay the earlier learned head and check its decoded instructions against the archive. For a solved candidate with lengths a and b, the scorer estimates the mass of rules satisfied within 3 mm. The no-gather term is its probability times the indicator of |a − b| ≤ 3. For each donor side s and removed fraction bin u, we add the joint probability of s and u if |(1 − u) Dₛ − Rₛ| ≤ 3, with Dₛ and Rₛ the proposed donor and receiver lengths. We sum log masses over stitches, flooring each mass at 10⁻⁹. Independence is a scoring approximation. Controls sum masses or sum log probabilities of the proposed roles. We prefer valid drawings passing cut checks, then valid drawings, then the highest prior. Priors break score ties. This diagnostic costs an extra model and up to four solves.

| Choice | Switches from Shared | T2 | Strict | Verified | Exact verified | Projected hits on 648 |
|---|---:|---:|---:|---:|---:|---:|
| Prior |0|138|77|75|51|70|
| Log mass |97|141|80|78|52|69|
| Sum of masses |97|140|80|78|52|67|
| Role |74|130|75|74|50|76|

[Log mass](../reports/garment_modes_results.csv) gains three verified cases over Shared with no losses. Against Original it gains four and loses one (0.77 points, [paired interval](../reports/garment_modes_contrasts.csv) −0.26 to 2.06, descriptive p = .375). All four net gains in the no-gather group accompany one net loss in the nonmodal group. IoU is .6631 and F1 is .6609. No choice improves both verification and nonmodal hits over Original. We retain Original and prioritize testing the coverage of amount proposals before closure.

## Replay

Start with the [role exchange](role-amount.md#replay) and the [structural audit](contour-audit.md#replay) for bounds and invariant declarations. Use a new private directory M under the home directory. Each stage runs a pilot before the larger pass. The training pilot has separate weights. Draw and grade pilots use the full fit and reuse their sealed first eight rows.

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
both scripts/train_garment_modes.py "${args[@]}" "$M/fit"
both scripts/draw_garment_modes.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$M/fit" "$Z/draw" "$M/draw" --workers 3
both scripts/grade_garment_modes.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$M/draw" "$V/bounds" "$M/grade" --workers 4
both scripts/audit_garment_modes.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$M/draw" "$M/audit"
both scripts/choose_garment_modes.py "${args[@]}" "$F/full" "$Z/draw" "$M/draw" "$M/choices"
both scripts/grade_mode_choices.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$M/draw" "$M/grade" "$M/choices" "$M/selected" --workers 3
both scripts/diagnose_garment_modes.py "$Z/draw" "$M/draw" "$V/bounds" "$M/grade" "$M/selected" "$M/diagnose"
for f in partition ceiling; do cmp "$M/diagnose/all/$f.csv" "reports/garment_modes_$f.csv"; done
for f in scores moves gates invariant paired; do cmp "$M/grade/all/$f.csv" "reports/garment_modes_$f.csv"; done
for f in fixed capacity; do cmp "$M/audit/all/$f.csv" "reports/garment_modes_$f.csv"; done
for f in results contrasts; do cmp "$M/selected/all/$f.csv" "reports/garment_modes_$f.csv"; done
python -B scripts/plot_garment_modes.py
python -B -m pytest -q -p no:cacheprovider tests/test_{garment_modes,grade_garment_modes,audit_garment_modes,choose_garment_modes,diagnose_garment_modes,garment_mode_tables}.py
```

Only aggregate counts and effects leave the private study directory. The [paired comparisons](../reports/garment_modes_paired.csv) resample designs together 10,000 times, seed 1212, and give percentile intervals for the mean difference. Paired effects, IoU, F1 and gate confidences are in millionths. Changes in seam counts are expressed as mean counts per design in the same units. Two-sided sign tests on non-ties are descriptive. Binary contrasts give the exact conditional McNemar test. Bootstrap intervals omit training variation.
