# What can changing a seam partner fix?

## Image-only planning

On the [predefined development split](conditional-links.md) all three planners produced 500 valid plans. They use identical image scores and exact-cover constraints. Joint sums mask and link scores, Half halves all link scores and Conditional normalizes incident choices given each mask. We reproduced all 388 previously recorded Joint action streams and structural scores. The remaining 112 are also development examples.

| Planner | Correct panel count | Stitch count | Both | Panel multigraph | Oriented order | Signed contour |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 409 | 327 | 325 | 316 | 301 | 177 |
| Half | 412 | 329 | 328 | 317 | 303 | 176 |
| Conditional | 416 | 329 | 328 | 318 | 305 | 179 |

Relative to Joint, Conditional changed 67 plans. It recovered 11 panel graphs and lost nine (difference +0.4 percentage points, paired 95% interval −1.4 to +2.2). On the 111 signed contour graphs absent from training the three methods recovered 37, 37 and 36 multigraphs respectively, with identical totals of 29 oriented orders and six exact contours. On the earlier 388 images all recovered 242 multigraphs. Among those 388, the 34 unseen multigraphs gave three, three and five hits. These subsets overlap. The [drawing comparison](conditional-drawings.md) passed its entry criterion. The observed differences provide little evidence for preferring Conditional.

[Counts](../reports/conditional_scores.csv) · [paired changes](../reports/conditional_pairs.csv)

## Fixed predicted boundaries

A panel mask declares its occupied edge positions. Replacing seam partners at fixed masks preserves the number of panels, the total stitch count and the multiset of panel degrees, including isolated panels. A self-seam uses two positions on its panel. Failure of any invariant rules out graph agreement even if arbitrary partners are allowed. Passing these checks alone cannot certify agreement in general.

| Planner | Wrong panel or stitch count | Of the remaining cases, wrong degree multiset | Other misses | Correct multigraph |
|---|---:|---:|---:|---:|
| Joint | 175 | 9 | 0 | 316 |
| Conditional | 172 | 10 | 0 | 318 |
| Conditional, unseen 111 | 71 | 4 | 0 | 36 |

Thus changing partners alone cannot recover any of these incidence misses. The same observation does **not** extend to sewing order. We fixed each predicted mask and independently solved the link problem again. Matched image scores reproduced every action. Shifting only the link scores cyclically by 250 designs left Conditional incidence unchanged on every example, but reduced oriented agreement from 305 to 254 (53 gains and two losses in favor of aligned images) and exact agreement from 179 to 152. The mask still depends on the correct image. This intervention cannot measure the total value of image conditioning.

In 484 Conditional cases the vocabulary forced a unique named pair-count vector. In 166 of them the anonymous graph was wrong. These overlap the failures above. Only 193 cases had unique edge partners. [Predicted-mask audit](../reports/predicted_masks_scores.csv)

## Supplied boundaries, diagnostic only

Here we supply reference panel names, boundary sizes and all occupied positions. An [exact-cover search](mask-pair-freedom.md) reached its limit on one case. An independent integer program checked every case, minimizing agreement with one feasible assignment separately at each resolution. Agreement in every group at the minimum certifies uniqueness. It agreed on the 499 resolved cases and found alternatives on the last. One case lacks vocabulary support and one has no feasible cover. Both remain in the denominator.

| Named output | Unique among 498 feasible | Correct with matched image / 500 | Correct with shifted image / 500 |
|---|---:|---:|---:|
| Pair counts | 482 | 494 | 485 |
| Edge partners | 188 | 427 | 330 |
| Partners with flip | 152 | 404 | 303 |

Every forced value agreed with the reference at its resolution. Among 310 cases with alternative edge partners, aligned scores recovered 239 and shifted scores 142. Among the 111 unseen targets only five had unique edge partners and 97 had unique pair counts. Supplying the mask therefore discloses much of the answer at the panel level. Comparing a supplied-mask score to autonomous generation would overstate the planner's ability.

[Original search](../reports/mask_freedom.csv) · [certificate](../reports/mask_certificate_freedom.csv) · [matched comparisons](../reports/mask_certificate_pairs.csv)

## Reproduction order

Use the sealed boundary fit and the same paired image features. Run each stage with `--first` then without it. The scripts check the development order and require replay of ranks 1–8 and 113–120. Call `plan_conditional_links.py`, `grade_conditional_links.py`, `audit_conditional_masks.py`, `certify_mask_freedom.py` and `audit_predicted_masks.py` in that order. Each accepts `--help` for the source directories. The two supplied-mask diagnostics never feed the generated plans. Only aggregate tables are published.

![Incompatible degrees and scores under shifted links](../paper/conditional-masks.svg)

## Independent garment verification

We used the [frozen drawing comparison](conditional-drawings.md). Every plan was passed to the same two-pass drawing pipeline under Separate, followed by independent matching. Rejected generations stay in the denominator and receive zero IoU and F1. The original Plain generator rejected 15 designs. All bundle plans produced valid drawings. No further solver or instruction failures occurred.

| Planner | Complete | T2 | T2 and complete | Cut failures | Verified | Exact and verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 183 | 179 | 113 | 67 | 111 | 78 | .7012 | .7127 |
| Joint | 184 | 181 | 118 | 80 | 115 | 76 | .7410 | .7694 |
| Half | 182 | 180 | 116 | 80 | 113 | 76 | .7421 | .7697 |
| Conditional | 182 | 179 | 115 | 77 | 113 | 77 | .7422 | .7704 |

The primary comparison lost three verifications and gained one for Conditional versus Joint (−0.4 points, paired 95% interval −1.2 to +0.4). Against Plain it gained ten and lost eight (+0.4 points, −1.2 to +2.2). IoU and pairing F1 increased relative to Plain by .0410 and .0577 respectively. These planners have different priors and rejection rates. On 111 unseen contours, Plain, Joint, Half and Conditional verified four, seven, six and six. Each verified one design with exact structure. Conditional satisfied its own requests on 475 of 500 designs, far above its 113 independent successes. Retain the original Joint score for the comparison of training changes.

[Garment scores](../reports/conditional_garments_scores.csv) · [paired changes](../reports/conditional_garments_pairs.csv)

## Training the occupied boundary

The [degree experiment](mask-degrees.md) reproduced the original training history and all parameters of the final Joint model. All three fits returned valid plans on every image. Weight doubles the existing mask loss and Degree adds the negative log probability of the correct degree.

| Fit | Stitch count | Degree multiset | Multigraph | Oriented order | Signed contour |
|---|---:|---:|---:|---:|---:|
| Joint | 327 | 316 | 316 | 301 | 177 |
| Weight | 335 | 323 | 321 | 307 | 184 |
| Degree | 338 | 329 | 328 | 319 | 186 |

Degree versus Weight recovered 19 panel graphs and lost 12 (+1.4 points, paired 95% interval −0.8 to +3.6). Relative to Joint the corresponding counts were 24 and 12 (+2.4 points, 0 to +4.8). Degree still produced too few stitches on 111 images and too many on 51. Across all designs it omitted 542 stitches and added 195 by count, compared with 520 and 246 under Joint. More exact counts can coexist with larger deficits. One Degree case had the correct degree multiset and an incorrect multigraph.

Among the 111 unseen contours, Joint, Weight and Degree recovered 37, 34 and 37 multigraphs, 29, 28 and 31 oriented orders and six, seven and six exact graphs. Degree passes the prespecified gate for drawing, with inconclusive evidence for the primary contrast. We will compare Degree against Weight and Joint on independent verification, with paired 10,000-resample intervals and the same diagnostic endpoints as above. Keep all cases. Reuse a sealed drawing only for identical actions on the same image. A gain in panel incidence alone cannot establish better garments.

[Degree totals](../reports/degree_scores.csv) · [paired changes](../reports/degree_pairs.csv)

The location of the intervention matters. [SewFusion, section on Panel-Forcing](https://arxiv.org/html/2609.23548v1) trains geometry generation under predicted topology while keeping the topology training teacher-forced. [Wang et al.](https://arxiv.org/abs/2607.21213) infer coarse and fine correspondence given panel shapes. Our degree experiment changes which boundaries are emitted from an image before geometry and matching. Neither paper supplies a directly comparable score. [Our prior training-context experiment](training-contexts.md) changed the inputs to the instruction head and found no gain in verification. The present test does not establish that a single image uniquely identifies the hidden pattern.
