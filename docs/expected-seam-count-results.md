# S449. Preserving the predicted stitch total restores the graphs lost to role selection

[Protocol](expected-seam-count.md) · [Error decomposition](../reports/seam_edits_direction.csv) · [Scores](../reports/seam_count_scores.csv) · [Paired differences](../reports/seam_count_pairs.csv) · [Decision](../reports/seam_count_gate.csv)

**Decision.** Do not advance to coordinate generation. Holding the original predicted count restored the same graph successes as Late without recovering a single additional correct graph. All three policies were already below Height on the primary novel-graph comparison.

## Which changes matter?

[S448](expected-seam-edits-results.md) introduced a score for individual directed stitches. Late chose the layout by address and flip, then chose its instruction list. Joint also let uncertainty about the operation and donor affect layout selection. The count control was registered after the first 500 blind predictions were sealed, before independent scores were inspected. We fixed the stitch total at Late's prediction. The model still chose the panels, masks, partners and roles. We enforced no reference counts.

![Cost and accuracy of layout changes by stitch count](../paper/seam_edits.svg)

On the 29 designs with fewer stitches, Joint predicted 61 fewer seams in total. Removing ambiguous roles saved 21.691 units of predicted penalty while costing 9.879 units of predicted structural utility. The net expected reduction was 11.813 edits before rounding. The reference showed 70 fewer edits, but seven previously correct graphs were lost and one was recovered. On the five designs with more stitches, two graphs were lost and none recovered. On 16 designs with a different layout but the same total, there were 16 fewer edits and no change to which graphs passed. The remaining 450 layouts did not change.

## Solve again with the predicted count fixed

For the 466 designs where Joint already had the predicted number of stitches, its optimum remained feasible and optimal under the added constraint. We reused that solution. We reran the integer solver on the other 34 and checked that every objective was between the feasible Late score and the unconstrained Joint optimum. All 34 returned legal layouts. Of these, four differed from Late, leaving 20 distinct layouts across all 500.

| Policy | Graph / 500 | Signed order | Exact discrete contour | Named program | Graph / 111 unfamiliar contours | Graph / 42 unfamiliar graphs |
|---|---:|---:|---:|---:|---:|---:|
| Height | 331 | 323 | 195 | 77 | 38 | 8 |
| Late | 283 | 273 | 169 | 77 | 21 | 2 |
| Joint | 275 | 267 | 168 | 78 | 20 | 2 |
| Count fixed | 283 | 273 | 170 | 78 | 21 | 2 |

Against Joint, fixing the predicted count recovered nine multigraphs and lost one (+1.6 points, paired 95% interval +0.40 to +2.98). Total edit errors increased by 46 (+0.092 per design, −0.060 to +0.258). Against Late, the constrained decoder had exactly the same multigraph and signed order passes, gained one complete named program and made 38 fewer edits. Its two changed layouts on the 42 unfamiliar graphs produced 16 additional edits. None of the four policies recovered a complete named program on those 42 images.

The fixed count was itself correct on only 296 of 500 designs, versus 340 with Height. The experiment explains the incremental graph loss from adding role selection to Edge. It cannot explain the entire gap to Height by changes to that count. Each result concerns the predicted layout and commands before any continuous coordinates or sewing simulation.

See [S448 reproduction](expected-seam-edits-results.md#reproduction) for fresh runs and all hashes.
