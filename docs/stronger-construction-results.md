# Stronger seam fitting recovers clean designs and misses the stitch F1 criterion

**The [screen](stronger-construction.md) stopped on stitch F1.** The [first construction](contour-covariance-results.md) preserved more outlines but left too many seams outside tolerance. We increased the seam penalty sixteenfold with the same four iterations, unchanged predicted rules and the same covariance anchor. This follow-up uses the same 500 development images, including the fourteen failures which motivated the intervention.

## New drawings and independent matches

All 500 proposals were valid under each method. Each drawing was independently matched to the reference after construction. Clean requires complete matching of all generated and reference seams, a passing cut check and independent seam residuals at most 3 mm. Own checks only the method's predicted requests. Motion is the mean over designs of the largest vertex L1 displacement from Free. There is no displacement limit during construction.

| Method | Complete | Complete and cut-safe | Clean | Own | Cut failures | Mean IoU | Stitch F1 | Motion (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NoEase | 181 | 173 | 111 | 421 | 89 | .7402 | .7729 | 31.4 |
| Full | 180 | 180 | 100 | 213 | 57 | .7483 | .7696 | 42.7 |
| Strong | 180 | 180 | 118 | 488 | 60 | .7477 | .7694 | 45.3 |

Relative to NoEase, Strong gained eight clean designs and lost one. Of the eight, three previously failed to match all seams, three failed cutting and two first failed length. One previously clean design lost complete matching. Of the 9,139 stitches assigned to identical ordered reference targets, 45 changed from failing to passing and 15 from passing to failing. Another 347 switched targets, 729 lost an assignment, 714 gained one and 3,063 were unmatched under both. Assignment changes are outside the repair count.

The increase of 1.4 percentage points for clean designs had a 95% interval of +0.4 to +2.6 by design and +0.37 to +2.61 by signed contour group. IoU increased by .007576. F1 decreased by .003491 (group interval −.013132 to +.006171). The prespecified .002 bound uses the point estimate even when the interval spans zero. The [decision](../reports/strong_gate.csv) rules out proceeding to final projection with this candidate. The largest single vertex move reached 742.19 mm, a further reason to guard against severe deformation. These repeatedly examined observations support development decisions only.

[All scores](../reports/strong_scores.csv) · [Paired intervals](../reports/strong_effects.csv) · [Assignment and failure counts](../reports/strong_addresses.csv)

## Which changes survived outside the selected examples?

| Support | Designs | NoEase clean | Full clean | Strong clean |
|---|---:|---:|---:|---:|
| Selected losses | 14 | 14 | 0 | 14 |
| All others | 486 | 97 | 100 | 104 |
| Unseen signed contours | 111 | 4 | 1 | 5 |
| Unseen panel multigraphs | 42 | 0 | 0 | 0 |

Only the first two rows partition the sample. The selected gains survived fresh rematching, accounting for 14 of the 18 improvements over Full. All seven net gains over NoEase arose outside the selected examples. The 486 were also used during method development. On the 42 unseen panel graphs, Strong satisfied its own instructions on 38 designs and matched all the reference seams on none. Better agreement with the generated requests alone provides no evidence for topology generalization.

## Where did the F1 loss arise?

Every generated stitch index and pair is identical across the two drawings. The evaluator first assigns panels by centroid-aligned Chamfer cost, then assigns edges for each matched panel pair. We [crossed these steps](../reports/strong_attribution.csv) as a post hoc diagnostic. We fixed one drawing's panel assignment and redid edge matching with each drawing. The diagonal cells reproduce the two independently scored results for every design. Off-diagonal cells require evaluator information and are unavailable at generation.

| Panel assignment | Geometry for edge matching | Mean stitch F1 | Correct stitch pairs |
|---|---|---:|---:|
| NoEase | NoEase | .772897 | 10,215 |
| Strong | NoEase | .768621 | 10,178 |
| NoEase | Strong | .773399 | 10,230 |
| Strong | Strong | .769406 | 10,200 |

On 292 designs the panel assignment stayed identical. These gained three correct pairs in total. The other 208 lost 18. F1 is averaged per design, so one lost stitch can matter more on a smaller pattern. Changing only the panel assignment reduced F1 with both edge geometries. Averaging the two orders of replacement attributes −.004134 to changing panel correspondence and +.000643 to changing edge geometry, summing to −.003491. The two components are computed from unrounded table totals in parts per million, with one rounding per design. For example, the panel contribution equals the mean of the differences down each fixed edge-geometry column. This decomposition localizes sensitivity in the metric. It cannot establish that the original pairing was semantically right in every ambiguous case.

On the 42 unseen multigraphs, panel correspondence changed for 34 designs. The two contributions to the total true positive change were −35 and +9. The next design question is how to preserve the distinctive shape of each generated panel while allowing coordinated vertex motion. A useful control would limit changes in the relative contour positions of visually similar panels using only generated geometry during construction. Keep fresh reference matching for evaluation. Freezing a privileged assignment would mask the observed trade-off.

## Reproduction

Use the same private archives and environment as [the covariance study](contour-covariance-results.md#reproduction). The selected replay uses two pilot cases. The other three stages use the same 16 as the original screen. Run each stage to completion before opening its outputs in the next.

```bash
for flag in --first "" --published; do
    python -B scripts/replay_covariance_losses.py "$star" "$paired" $flag
done
for flag in --first ""; do
    python -B scripts/draw_stronger.py "$star" "$paired" $flag
done
for script in grade_stronger attribute_strong_f1; do
    for flag in --first "" --published; do
        python -B "scripts/$script.py" "$star" "$paired" "$refs" $flag
    done
done
python -B -m pytest -q -p no:cacheprovider tests/test_published_{covariance,stronger}.py
```
