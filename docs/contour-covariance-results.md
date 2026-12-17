# Panel covariance reduces cutting failures but leaves more seams out of tolerance

The [registered screen](contour-covariance.md) failed. Keep NoEase as the comparator. Full improves average panel overlap and reduces cut failures. On 500 development designs it loses eleven clean designs and .003276 in stitch F1. Both violate the [decision rule](../reports/covariance_gate.csv). No final execution was run on these candidates.

![Initial designs passing independent checks and paired differences against controls](../paper/contour_covariance.svg)

## What changed

For the same 500 image-conditioned Joint plans, the [construction](../paper/contour_covariance.md) changes vertices while holding panel structure, stitch pairs, curve parameters and placement fixed. The training set contributed 109,440 panels to 866 slot and sewn-edge mask classes. Of 4,983 generated panels, [two panels on a single design](../reports/covariance_support.csv) had fewer than two training examples. Singleton classes cannot explain the scale of the losses.

Every method returned all 500 proposals. Matched requires all 13,992 proposed and 14,266 reference joins to be accounted for within their respective designs, one for one. Safe adds a passing cut check and Clean further requires each independently matched directed residual to be at most 3 mm. Cut failures are counted on all drawings. Motion gives the mean and maximum across designs of the largest vertex L1 move in millimeters relative to Free. Construction has no 10 mm bound. Values describe the initial drawings, before any final solve.

| Construction | Matched | Safe | Clean | Cut failures | IoU | Stitch F1 | Motion mean / max |
|---|---:|---:|---:|---:|---:|---:|---:|
| NoEase | 181 | 173 | 111 | 89 | .7402 | .7729 | 31 / 455 |
| Isotropic | 178 | 169 | 108 | 105 | .7436 | .7715 | 28 / 621 |
| Diagonal | 186 | 177 | 106 | 87 | .7464 | .7781 | 33 / 620 |
| Prior | 184 | 184 | 4 | 41 | .7501 | .7712 | 26 / 262 |
| Equal | 179 | 177 | 79 | 78 | .7394 | .7651 | 49 / 452 |
| Full | 180 | 180 | 100 | 57 | .7483 | .7696 | 43 / 619 |

The [paired counts](../reports/covariance_pairs.csv) give 14 gains and seven losses for Safe versus NoEase. For Clean there were four gains and 15 losses. Across 325 signed contour groups, the [95% paired intervals](../reports/covariance_effects.csv) span −0.40 to +3.17 percentage points for Safe and −3.95 to −0.59 for Clean. These intervals describe a repeatedly used development set.

At fixed covariance, Full versus Equal gained 25 clean designs and lost four. The effect of +4.2 points had a design interval of +2.2 to +6.4 and a grouped interval of −0.41 to +10.06. Only six groups gained on balance and three lost. This supports retaining gathering as a control in future tests. It does not establish a general advantage over equality, or over the original constructor.

On the [111 unseen signed contours](../reports/covariance_scores.csv), one design gained Safe and two lost it. The registered requirement of at least one gain was met despite a net loss. Clean dropped from four to one. Among 42 unseen panel multigraphs, none of the six methods yielded a clean design. These are training support strata within the same development set.

## New violations on common targets

The [address partition](../reports/covariance_addresses.csv) accounts for all 13,992 generated joins. Compared with NoEase, 9,145 retained the same ordered reference, 347 switched, 723 lost a match, 697 gained one and 3,080 were unmatched twice. Full corrected 49 violations and introduced 264 on stable targets. The [predefined failure order](contour-covariance-analysis.md) attributes one of the 15 lost clean designs to matching and 14 to seam length.

A [post hoc audit](../reports/covariance_lengths.csv) compared the exact operation used for fitting with the independently transferred one. It counts all new violations by type on stable addresses. The last five columns apply only when the reference and construction both request equality. The fit uses equality for small ease. Of 214 such new equality violations, 211 also had a predicted equality instruction and three had predicted ease. The fitting quadrature itself put all 214 outside 3 mm after undoing the normalization. The discrepancy with the evaluator was at most 0.1 mm for each, and 114 involved only straight lines. The normalized residual exceeded three for 91 of the 214. The objective uses this normalized residual as a soft cost with no explicit feasibility constraint.

## Follow-up on the fourteen losses

Thirteen of the fourteen designs lost first to length had a new equality failure on a stable address with a correct equality instruction. Across all designs, 213 of 214 new equality failures occurred in drawings accepting all four steps. This motivates a post hoc two-by-two replay on exactly the fourteen losses. Cross four versus twenty iterations with the original penalty versus sixteen times that penalty (fourfold reduction of the residual scale). Restart at the same learned anchor and keep all predicted instructions fixed. Require the original four-step draw to reproduce. Count invalid results as failures, recheck cutting, record residuals on the original Full reference assignments, and retain changes in both directions. No rematching or final projection. The frozen assignments are for scoring only. This is a selected failure diagnostic. It cannot change the original screen or estimate incidence across the development set.

If additional steps alone recover more of the fourteen designs than increased weight alone, revisit stopping. If weight alone recovers more, test feasibility constraints before further changes to the shape model. If tied, inspect residual movement and collateral violations. Neither intervention can address an incorrect graph.

## Reproduction

Use the existing private training and development archives from [typed construction](typed-construction-results.md). Source and protocol digests are checked before reuse.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for flag in --first ""; do
    python -B scripts/contour_covariance.py "$paired" "$star" $flag
done
for flag in --first "" --published; do
    python -B scripts/grade_contour_covariance.py "$star" "$paired" "$refs" $flag
done
python -B scripts/compare_contour_covariance.py "$star"
python -B scripts/compare_contour_covariance.py "$star" --published
python -B scripts/diagnose_covariance_lengths.py "$star" --published
python -B scripts/plot_contour_covariance.py
```
