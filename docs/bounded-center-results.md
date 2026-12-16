# Does stabilizing training improve generated patterns?

The fallback prevents the [large training-coordinate excursions](centroid-results.md). Its effect on actual images is small and mixed. The [registered comparison](bounded-centers.md) used the same 500 development images, predicted sewing plans, Separate instructions, inference budget and evaluation in every arm. Each arm produced a drawing and a solution on all inputs. The independent audit recovered all original three-arm scores.

| Head | Complete matches | Verified | Joint | T2 | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 115 | 60 | 181 | 80 | .740994 | .769419 |
| Shape | 187 | 117 | 60 | 183 | 82 | .739998 | .766015 |
| Graph | 191 | 117 | 61 | 183 | 85 | .739515 | .772445 |
| Guarded Shape | 190 | 118 | 59 | 180 | 75 | .742339 | .772522 |
| Guarded Graph | 187 | 118 | 60 | 180 | 81 | .741903 | .767930 |

**Retain the original Free baseline.** Guarded Graph gained three verifications and lost two against Graph. The difference was +0.2 percentage points (paired 95% interval −0.6 to +1.0, graph-cluster interval −0.66 to +1.08). Mean IoU rose by .002388, but joint success fell by one and pairing F1 fell by .004516. The center change fails both of these requirements.

Under the same guard, Graph gained two verifications and lost two against Shape. Complete matches gained four and lost seven. Of the 103 original Free panel conflicts, guarded Shape recovered ten complete matches and guarded Graph seven. Across all five methods the number of verifications on 111 unseen signed contours remained seven. No method completely matched any of the 34 previously identified novel panel multigraphs. Improving numerical stability did not establish an advantage from the assignment term.

## Supplementary cut check

A [failure in the separate editing study](edit-transfer-results.md#why-did-four-meshes-fail) motivated a post hoc test for transverse interior intersections of straight edges with quadratic or cubic Bézier edges. Among 2,097 policy outputs passing the original T1 check, 19 had such a crossing. The counts in table order were 6, 5, 4, 1 and 3. These are repeated predictions on the same images. For each flagged output the drawing already contained at least one such intersection before the final projection. This observation does not establish that the same edge pair was involved.

None of the 19 was counted as verified or jointly successful. Applying the additional rejection would increase cut failures to 86, 87, 89, 76 and 84 respectively. The original scores above stay fixed. The additional check does not cover tangencies, all curve pairs or physically valid cutting.

[Scores](../reports/bounded_centers_scores.csv) · [paired tests](../reports/bounded_centers_pairs.csv) · [graph intervals](../reports/bounded_centers_clusters.csv) · [overlap](../reports/bounded_centers_overlap.csv) · [pre-projection scores](../reports/bounded_centers_initial.csv) · [transitions](../reports/bounded_centers_transitions.csv) · [additional crossings](../reports/bounded_centers_crossings.csv)

Use the CPU environment and private root from [reproduction](../paper/reproduction.md#applying-the-predeclared-decisions). Verify the stored outputs and selection criteria first. For an independent reconstruction of the supplement, run the last two commands without `--bounded` for the earlier three heads as well.

```bash
nice -n19 "$py" -B scripts/check_bounded_evidence.py "$root" --published
nice -n19 "$py" -B scripts/curve_decision.py "$root" --bounded
nice -n19 "$py" -B scripts/audit_curve_intersections.py "$root" --bounded --first
nice -n19 "$py" -B scripts/audit_curve_intersections.py "$root" --bounded --published
```

## What can selecting a drawing recover?

For each design we asked whether any of the five drawings on its fixed Joint plan met each endpoint. Reference information enters only this retrospective lookup. Success requires one drawing that meets every condition of the endpoint. The [five-output pool](../reports/curve_pool.csv) bounds selection among these outputs only. It says nothing about a new drawing model or a different plan.

| First unmet requirement | All 500 | 111 unseen contours | 34 new multigraphs |
|---|---:|---:|---:|
| Stitch count | 173 | 68 | 27 |
| Panel count given correct stitch count | 2 | 2 | 2 |
| Panel multigraph given both counts | 9 | 4 | 2 |
| Complete correspondence | 109 | 25 | 3 |
| Instruction kind on every matched seam | 106 | 8 | 0 |
| Side and amount | 36 | 0 | 0 |
| Verification on a drawing with correct instructions | 2 | 0 | 0 |
| Self-consistency after those checks | 0 | 0 | 0 |
| Joint success | 63 | 4 | 0 |

Columns describe overlapping sets. Within a column the rows partition designs. The order allocates a failure when several properties disagree. It does not identify which intervention would rescue a case. Of 123 designs with a verified drawing, 60 lacked a verified drawing with fully correct instructions. No case combined verification and full instruction recovery exclusively across different drawings. On 111 unseen contours, selection recovers one more verified drawing than Free and no more joint successes. The 34 new multigraphs come from the prior 388 images.

To reproduce, use the same private root and run `scripts/audit_curve_pool.py "$root" --first`, then replace `--first` with `--published`. The program validates both sets of case hashes, the common plan scores and the denominators.
