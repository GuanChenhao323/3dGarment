# Can the image identify the amount of gathering?

The [edge-vector study](panel-vectors.md) showed that supplying the right gather instructions before closure can change feasibility. The earlier [direct image branch](image-amount.md) reduced average request error on a different decoder without changing verification. Here we ask whether each seam should select different spatial evidence to infer its ratio. The [dated record](../reports/daily/2026-12-13.md) separates the primary comparison from subsequent diagnostic work.

**Decision.** Conditioning a spatial query on a specific seam did not improve the number of verified designs over using one query for the whole garment. The shared query verified 110 of 500, identical in count to the prior model and to constant 1.10. A subsequent fallback verified 112 on the same development cohort, with slightly lower IoU than the prior model and no additional exact verifications. This is exploratory evidence. We retain the prior model as a control.

![Gathers within tolerance versus independently verified designs](../paper/spatial_ratio.svg)

## Controlled change

The frozen Plain model chooses the panels, edges and stitch pairs from one image. We keep the same Free edge vectors, predicted gather positions and donor directions as the Late arm. A ratio r requests a receiving length D/r at donor length D. We change the ratio both before weighted panel closure and in the downstream 10 mm solver. No validation declarations enter the autonomous forward pass. The 500 development images are repeatedly used, and the proposed 2,000-input test remains sealed.

For each directed pair, concatenate four frozen endpoint states and their predicted coordinates to form 392 features. The direct image branch reads a 12 by 12 grid of brightness, contrast and eight gradient bins per cell from the same render. We verify the ordered render hashes against the generator cache. Standardization uses the training mean and standard deviation with a 0.01 floor and clipping at five standard deviations. Each cell also receives its normalized x and y and their squares. A two-layer network produces four keys and values of widths four and eight. Dot products use a factor of 0.5 before softmax over cells.

* **Common** queries the grid using the mean over all predicted pairs in both orientations. This is one query per garment, with a separate directed endpoint branch per seam.
* **Local** uses the same network with the current directed pair as the query. Both use layer normalization and a linear query map. Both receive 64 endpoint features and 32 attended values in the readout. Local can attend anywhere in the image. It has no projection of the seam onto the body.
* **Shift** runs Local with the preceding image in the direct branch, wrapping at the first input. The frozen endpoint features and action history still represent the intended image. This intervention can introduce an unrelated style.
* **Late** retains the archived independent ratio model. **Modal** predicts 1.10 wherever the classifier calls for a gather. These are contextual baselines. The matched learning comparison is Local versus Common.

The two new heads share seed 1212, initialization, architecture, data order and optimizer. Training uses reference actions and the donor direction from the program. The query mean includes all pairs and both orientations, regardless of the training labels. Each epoch has 55,096 gather targets on 10,000 designs. We use 18 epochs, AdamW with weight decay 0.01, a cosine schedule from 0.003 to 0.0003 and unit gradient clipping. We skip batches without gathers. The 128-design, two-epoch pilot has 788 gathers. Inference uses generated actions and directions except in the indicated diagnostics.

We reuse the [inverse ratio law](inverse-gather.md). The target u = 1/r places its weight on adjacent atoms of a 257-point grid from 1/3 to 1/1.10. The loss adds cross-entropy and ten times the mean squared cumulative distribution error. For the unbalanced vector's predicted donor arc length D, the decoder finds a 6 mm receiving-length window of greatest predicted mass. It prefers the median when optimal. Otherwise it takes the midpoint of a maximizing span, breaking ties toward the median. The receiving-length proxy is D times the absolute difference in inverse ratios. It is measured before rescaling and closure. Subsequent changes to D and coupling between edges can invalidate a hit.

## Autonomous evaluation

All 500 images count. Each arm retained 15 generation failures and had no relation or solver rejection. The [main table](../reports/spatial_ratio_500.csv) tracks initial matches through solving. Independent verification also requires complete matching and stable cut checks under rematching, beyond T2. Exact verification additionally checks cyclic structure. Failed outputs receive zero IoU and stitch F1. CD averages only valid outputs.

| Policy | Complete | T2 | Verified | Exact verified | IoU | Stitch F1 | CD (mm) | Errors before | Fixed | New | Errors after / matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Late | 181 | 171 | 110 | 77 | .70109 | .71219 | 17.64 | 1,055 | 21 | 5 | 1,039 / 8,983 |
| Modal | 180 | 172 | 110 | 77 | .69370 | .70706 | 17.85 | 1,042 | 22 | 1 | 1,021 / 8,898 |
| Common | 184 | 172 | 110 | 75 | .69950 | .71338 | 17.70 | 1,027 | 33 | 11 | 1,005 / 8,965 |
| Local | 181 | 169 | 106 | 73 | .69919 | .70903 | 17.97 | 1,042 | 25 | 20 | 1,037 / 8,956 |
| Shift | 180 | 169 | 106 | 73 | .69928 | .70498 | 17.99 | 1,035 | 30 | 12 | 1,017 / 8,904 |

Local gained one verification and lost five against Common, a difference of −0.8 percentage points (95% paired interval −1.8 to 0.0). Local and Shift verified exactly the same designs. All five verified four designs in the 111 unseen graphs, one with exact structure each. This measures graph novelty within the data. Generalization outside the component library remains untested. The [paired comparisons](../reports/spatial_ratio_paired_500.csv) use 10,000 design resamples, seed 1212, conditional on a single training run.

The [family breakdown](../reports/spatial_ratio_family_500.csv) reveals different successes. All arms verified 87 of 162 designs with no reference gathers. On 35 designs with all ratios rounding to 1.10, Late and Modal verified 23, Common 21 and Local and Shift 18. Among 303 designs containing a different ratio, Common verified two without exact topology. Local and Shift verified the same single design with exact topology. Late and Modal verified none. Only 65 of 303 had complete initial matches for Common.

### Did the ratios improve?

For a separate [fixed-match check](../reports/spatial_ratio_requests_500.csv), transfer the reference to the Late drawing once. Of 986 matched nonmodal gathers, 752 have the correct predicted role and direction. Keep the initial donor length and this set fixed for all policies. A hit has at most 3 mm request error.

| Prediction | Hits / 752 | Mean absolute error (mm) |
|---|---:|---:|
| Late | 121 | 20.12 |
| Modal | 15 | 59.69 |
| Common | 146 | 20.31 |
| Local | 134 | 20.93 |
| Shift | 105 | 26.61 |

Local reduced error relative to Shift by 5.68 mm (95% interval 3.28 to 8.20 mm). The hit rate difference was +3.86 percentage points (−0.26 to +7.83). Against Common it was −1.60 points (−6.96 to +3.28). The [cluster bootstrap](../reports/spatial_ratio_candidates_paired.csv) resamples designs and divides total paired changes by total eligible requests in each resample. It preserves dependencies between seams.

## What if the structure is known?

The [supplied-action comparisons](../reports/spatial_ratio_given_111.csv) use the correct anonymous topology and partners for 111 unseen graphs, still predicting geometry. In 93 designs containing at least one nonmodal gather, there are 961 such gathers. Predicted roles find 741 with the correct direction. A further diagnostic supplies all true gather positions and directions. Each approach uses its own predicted amounts. The final row supplies the actual amounts as well. Other seams are generated as equalities and reference ease is retained in evaluation.

| Amount | Hits with predicted roles / 741 | Hits with supplied roles / 961 | Reference feasible / 93 with supplied roles | Clean reference solve / 93 | Jointly feasible / 93 |
|---|---:|---:|---:|---:|---:|
| Modal | 32 | 60 | 7 | 6 | 0 |
| Common | 164 | 218 | 24 | 21 | 4 |
| Local | 153 | 199 | 21 | 18 | 1 |
| Shift | 156 | 222 | 16 | 14 | 2 |
| Declared | — | 961 | 79 | 52 | 78 |

Reference feasibility asks if one drawing within 10 mm simultaneously satisfies the true operations under the fixed-direction solver. Clean checks that solver's returned drawing. Joint feasibility additionally enforces the actual instructions used in generation. These conditions are separate. The [request table](../reports/spatial_ratio_given_requests_111.csv) gives the raw-length proxy. None of these counts is an autonomous success rate.

### Separating a probability law from a single decision

After inspecting the supplied-role results, we scored the full inverse-ratio distributions on the 961 requests. For independent samples X and X′ from the predicted law and declared inverse ratio u, we compute the continuous ranked probability score in mm as D (E|X − u| − E|X − X′| / 2). Lower is better. We also compare the deployed window with the inverse-ratio median and mean. These alternative decisions have no downstream scores.

| Direct image branch | Score (mm) | Window hits | Median hits | Mean hits | Predicted window mass | Observed window hits |
|---|---:|---:|---:|---:|---:|---:|
| Common | 16.219 | 218 | 214 | 188 | 28.7% | 22.7% |
| Common shifted | 17.422 | 198 | 162 | 144 | 29.8% | 20.6% |
| Local | 15.995 | 199 | 216 | 197 | 28.1% | 20.7% |
| Local shifted | 18.074 | 222 | 209 | 203 | 29.0% | 23.1% |

The [distribution scores](../reports/spatial_ratio_law_111.csv) show a Local benefit from aligned spatial inputs, −2.079 mm versus shifting (95% interval −3.213 to −0.941). The Local versus Common difference is −0.223 mm (−1.144 to +0.626). The window's expected mass exceeds the aggregate hit rate in all four cases. This is an aggregate calibration discrepancy. It does not locate the cause. With supplied roles the median improves Local's absolute error from 31.70 to 23.55 mm, yet no design meets every nonmodal request with Local under any of the three decisions. The [conditional intervals](../reports/spatial_ratio_law_paired_111.csv) resample contributing designs within each subset. Only seven designs contribute any 1.10 requests on these graphs. Resampling all 111 could leave that denominator empty. We changed the resampling unit for this table and confirmed all 111 case records were otherwise unchanged.

### Could an ideal selector rescue the available candidates?

Allow a separate choice per seam among Late, Modal, Common and Local, excluding shifted images. With true roles we use Late where the original role is correct and 1.10 otherwise. Even with the answer available for selection, this [candidate envelope](../reports/spatial_ratio_candidates.csv) hits only 353 of 961 nonmodal requests and every such request on three of 93 designs. A single choice per garment also covers three. The 608 uncovered requests cannot be fixed just by ranking these four values. This bound concerns requests at frozen donor lengths. It does not bound the results after moving vertices. In the autonomous row only matched requests are visible, so a design recorded there can still have unmatched reference gathers.

## Exploratory fallback after inspecting failures

The two Common gains over Late kept the same matched operations. The original three residual violations dropped to zero. The two lost designs had only modal gathers. Their four predicted requests were all within 3 mm of the request produced by 1.10, yet two final violations remained. Local gained one nonmodal design and lost five modal designs. Its ten predicted gathers on the losses also lay within that band. In each transition the original correspondence and operation lists were unchanged. These outcomes motivated a simple rule.

If at least one gather is predicted and every predicted gather satisfies D |1/r − 1/1.10| ≤ 3 mm, use the existing Modal generation and projection for the entire garment. Otherwise use the proposed arm unchanged. The [selector](../scripts/select_spatial_mode.py) chooses from frozen pre-closure lengths and model instructions before loading any scores. The development results informed the rule itself.

| Starting policy | Fallback count | Verified before | Verified after | T2 after | Exact verified after |
|---|---:|---:|---:|---:|---:|
| Late | 30 | 110 | 110 | 171 | 77 |
| Common | 31 | 110 | 112 | 174 | 77 |
| Local | 32 | 106 | 111 | 174 | 78 |
| Shift | 31 | 106 | 111 | 174 | 78 |

The [fallback scores](../reports/spatial_ratio_select_500.csv) and [families](../reports/spatial_ratio_select_family_500.csv) show that Common recovered both losses while retaining two gains. Against Late it gained two verifications and lost none (+0.4 percentage points, descriptive 95% interval 0.0 to +1.0). The [paired comparisons](../reports/spatial_ratio_select_paired_500.csv) show no change in exact verification and a −0.00159 IoU change (−0.00234 to −0.00087). The nonmodal result is 2/303. With only one seed, several contrasts and a post hoc decision, this cannot justify a superiority claim.

## Next decision

The [GarmentCode implementation](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py) stores gathering coefficients at sewing interfaces. [Inverse Garment Design with Visual Agents](https://arxiv.org/html/2610.15582v1) refines parameters of a garment program using feedback after simulation. We use free edge addresses and a single image, without that loop. Neither an image shift nor weak prediction establishes that a unique ratio is impossible to recover.

The next useful test is to separate numerical ratio recovery from preserving the underlying design parameter. Inspect whether the existing program traces identify which seam segments share a single source parameter, including separated edges and unequal lengths. Test source group supervision against independent predictions and the earlier [numeric agreement model](gather-peers.md) under identical action and image inputs. Use the same blind graph generation, and treat true groups strictly as diagnostic controls. Only pursue grouping if a controlled substitution improves coverage or edit consistency. Equal scalar values alone do not establish common design intent.

## Reproduction

Use the [panel-vector setup](panel-vectors.md#reproduction) through its final role substitutions. Keep its variables, including `H` for the vector runs. Set `CELL` to the original [cached image descriptors](image-amount.md), and `S` to a fresh server home directory. Case ranks, target operations, weights and drawings remain on the server. These commands use the same development renders and no test inputs.

```bash
set -e
mkdir -p "$S"
for mode in small full; do
  flags=()
  if [[ "$mode" == small ]]; then flags=(--small); fi
  "${py[@]}" scripts/train_spatial_ratio.py "${args[@]}" "$CELL" "$S/$mode" "${flags[@]}"
done
P=("$A/full/pred" "$H/draw")
C=("${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$W/given")
"${py[@]}" scripts/draw_spatial_ratio.py "${args[@]}" "$CELL" "$S/small" "${P[@]}" "$S/pilot" --first
for flag in --first ""; do
  "${py[@]}" scripts/draw_spatial_ratio.py "${args[@]}" "$CELL" "$S/full" "${P[@]}" "$S/draw" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_spatial_ratio.py "$PAIR" "$REF" "$H/draw" "$H/grade" "$S/draw" "$S/grade" --workers 4 $flag
  "${py[@]}" scripts/check_spatial_ratio.py "${C[@]}" "$H/check" "$H/roles" "$CELL" "$S/full" "$S/check" $flag
done
"${py[@]}" scripts/audit_spatial_candidates.py "$S/draw" "$S/grade" "$S/check" "$S/audit"
for flag in --first ""; do
  "${py[@]}" scripts/check_spatial_law.py "${C[@]}" "$S/check" "$CELL" "$S/full" "$S/law" $flag
  "${py[@]}" scripts/select_spatial_mode.py "$H/draw" "$S/draw" "$H/grade" "$S/grade" "$S/select" $flag
done
```

Use `python -B -m unittest discover -s tests -p test_spatial_ratio_tables.py` for the aggregate consistency checks and `python -B scripts/plot_spatial_ratio.py` to rebuild the figure. In the distribution contrast table, hit differences are in millionths and error differences in micrometres. The candidate table's original policy uses the previous ratio for correct roles and 1.10 for missing or reversed gathers when roles are supplied.

The [follow-up grouping experiment](gather-groups.md) tests shared ratio estimates, program interventions and transfer from one edited seam.
