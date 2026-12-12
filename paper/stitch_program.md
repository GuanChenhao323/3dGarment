# Learning executable seam relations for free-form sewing patterns

*Working manuscript, 12 December 2026. The quantitative results below audit archived image generations. The paired generator experiment is pending.*

## Research question

A garment designer can change a sleeve outline while keeping a cuff fixed. For a plain join the sleeve and cuff must agree in length. For a gathered join the sleeve can deliberately be longer, and both the side to gather and the amount matter. A seam pairing identifies which edges meet. How much more information must a generator supply for the two pattern pieces to remain compatible?

We study whether a generator can keep the freedom to draw individual panel contours while stating relations that a solver can enforce across panels. A procedural pattern supplies both geometry and construction decisions during training. At inference, the system must draw its own panels and name its own stitch endpoints from the design image. We test the resulting design against independent reference declarations and measure how much its contour and connectivity change.

## Method

### A program indexed by the generated stitches

For an ordered stitch list $S$, each $s_i=(a_i,b_i,f_i)$ references two generated edges by panel and local edge index. The flag $f_i$ specifies how their orientations align in sewing. A second list $R$ has one entry per stitch. An equality entry is symmetric. An ease or gather entry stores a type, a binary flag selecting the first argument from $a_i,b_i$, and a scalar parameter. This bit describes which side carries the excess material. It is independent of the sewing orientation flag. The compiler expands the entry into a constraint on the two referenced edges. This representation avoids predicting the same addresses twice. It requires the stitch and relation lists to stay in the same order.

For ordered seam lengths $L_a,L_b$ in millimetres, ease bound $e$ and gather ratio $r$, the directed residuals are

$$
d_{\mathrm{plain}}=|L_a-L_b|,\quad
d_{\mathrm{ease}}=\max(0,L_a/(1+e)-L_b,L_b-L_a),\quad
d_{\mathrm{gather}}=|L_a/r-L_b|.
$$

We report the fraction of matched seams exceeding 3 mm. A separate legacy T2 check may swap sides on reversed joins or issue an ease warning. We preserve that endpoint and report directed residuals separately. The present implementation covers seam relations. General vertex, dart and mirror constraints remain outside this representation.

### Solver and supervision

We collect declared relations by unordered edge pair and recover argument order from the declaration. Every supervised stitch must have exactly one relation. Construction declarations without a corresponding stitch do not provide labels for this experiment. The model sees an image and a common instruction. Training targets omit measured arc lengths. The geometry model stops after emitting panels and stitches. The program model appends its relations.

The local solver linearizes changes in length at endpoints of violated joins. It freezes incident circular arc endpoints, budgets at most 10 mm of $L_1$ displacement per movable vertex, and tests the proposed step and successive halvings against nonlinear lengths. A step must improve the excess residual objective and preserve joins already within tolerance under the supplied program. This safeguard cannot protect against an erroneous program. All evaluation arms use an independent reference map fixed before repair.

## Evaluation design

The planned primary comparison is post-solve joint generation versus raw geometry generation on 2,000 paired images, using a two-sided exact McNemar test on T2 passes. We additionally evaluate equal-length projection, the unsolved joint output, and the same geometry with matched reference relations. Reference substitutions are privileged diagnostics. Missing predictions, malformed programs and numerical failures remain in the denominator. We report panel IoU, contour Chamfer distance, stitch F1, structural agreement, and newly broken and repaired seams. Missing geometry contributes zero to IoU and F1. Chamfer distance is conditional on measurable contours and must include a denominator.

The current 4B paired development setup uses 10,000 training and 500 validation designs. Both arms receive identical prompts and images in the same order. The program targets have 7.42% more tokens, so equal optimizer steps do not establish equal compute. The proposal specifies an 8B backbone and a 4B ablation. The independent image reservation excludes earlier development cohorts, including 1,878 designs screened for a particular sleeve construction. This restriction changes the style distribution. Neither out-of-library coverage nor body generalization follows from this sample.

## Development study of correspondence ambiguity

### What changes when only panel order changes?

We replayed 453 archived image-only outputs from the geometry model. One prediction could not be decoded and one lacked a frozen reference. Both receive zero stitch F1 and fail T2. The remaining 451 designs contain 11,418 generated stitches and 11,662 reference stitches.

The baseline assigns panels by minimum total centroid-aligned contour Chamfer distance, then assigns edges within each matched pair by minimum total edge Chamfer distance. Repeated shapes can admit several panel assignments at the same cost. To assess sensitivity, we reversed reference panel iteration order while preserving every coordinate, stitch, name and edge index. A second control uses placement translation distances to break ties with a bounded perturbation and deterministic panel name ordering. Neither control reads the seam labels to select an assignment. We checked that total contour cost differed from the optimum by at most $10^{-8}$ mm.

| Correspondence rule | Matched stitches | Macro stitch F1 | Change in F1 with 95% interval | T2 passes / 453 |
|---|---:|---:|---:|---:|
| Original order | 8,291 | 0.7625 | Reference | 100 |
| Reversed reference order | 7,790 | 0.7221 | −0.0404 [−0.0511, −0.0306] | 99 |
| Placement tie break | 8,414 | 0.7720 | +0.0095 [+0.0049, +0.0149] | 101 |

Intervals are percentile intervals from 10,000 paired bootstrap samples of designs with seed 1212. They describe sensitivity within this development cohort. The order reversal changed matched stitch counts on 133 designs and changed T2 on one. The placement control changed matched counts on 51 designs and T2 on one. These changes measure a property of the evaluator. They do not demonstrate a generator improvement. We retain the original rule for the registered comparison.

### How much ambiguity can a panel tie explain?

For each predicted stitch we forced assignments for both incident panels together and solved the remaining linear assignment. Dummy assignments represent unmatched pieces when the two pattern sizes differ. We retain a candidate only when its total cost is within the tolerance above. The within-panel edge matcher stays fixed. This tests all supported correspondences for each individual stitch. Different stitches may require mutually incompatible assignments.

Of the 11,418 generated stitches, 7,494 matched a declared seam in every admissible panel assignment, 1,252 could gain or lose a match, and 2,672 never matched. Among the original 3,127 unmatched stitches, 455 had a matching alternative. We cannot assume a single consistent assignment recovers all 455. The remaining discrepancies may arise from contour errors, edge segmentation, within-panel correspondence or incorrect connectivity.

### A coordinate-independent structural check

We represent panels, vertices, boundary edges and seam pairs as distinct graph node types. Directed arcs preserve endpoint order. A panel node owns its boundary edges, and each seam node links its paired edges and carries its orientation flag. An isomorphism permits renaming panels and shifting the starting index of a closed loop. It does not certify geometry, material, semantic roles or fit.

| Among 451 gradable designs | Same oriented incidence graph | Different oriented incidence graph |
|---|---:|---:|
| All stitches correspond under geometric matching | 126 | 51 |
| Incomplete geometric matching | 50 | 224 |

Of the 51 geometrically complete cases with different graphs, 50 differed in the multiset of per-panel boundary edge counts and one differed in orientation. Boundary subdivision alone can change this graph. Conversely, geometrically inaccurate panels can retain correct connectivity. We therefore report the two checks separately. Only 54 of 453 original inputs simultaneously passed T2, achieved complete geometric stitch matching and preserved the oriented incidence graph.

### Serialization sensitivity

A strict decoder accepted 304 raw outputs. Recomputing only the two existing integer count fields from the panel and stitch arrays admitted another 81. We verified the decoded panels and stitches against the original tolerant parser. Of 385 accepted outputs, 384 had a reference. T2 passes with rejection counted as failure rose from 96 to 98 of 453. The primary comparison retains strict decoding.

## Reproduction

Run `python scripts/summarize_generated_structure.py reports` in the repository. The script checks ordered ranks and paired denominators in the three per-design count tables. Private source images, predictions and reference designs stay on the research server. The development archive is distinct from the reserved main study.

## Two-design downstream diagnostic

We selected pilot rank 1 for a gather edit and rank 4 for a change from T2 failure to warning after solving predicted relations. We exported and simulated each of the raw, equalized and predicted variants, plus one edit of rank 1. DXF export and simulation consumed the same pattern independently. All seven exports passed the line comparisons and external DXF audit with deviations below 0.007 mm. Increasing the first predicted gather ratio by 5% reduced the requested residual from 10.50 to 6.75 mm. The edit exceeded the 3 mm tolerance and lacked independent confirmation of the same directed gather.

We added the two reference patterns on the procedural body and replayed both the reference and raw patterns on a mean body. Mesh connectivity, rest geometry and initial positions were checked across bodies. None of the 13 CPU XPBD runs reached the static criterion within 240 frames. All had self-intersections at the last frame. In every reference run the entire garment ended below zero on the vertical axis. On rank 4 the reference started with zero intersecting triangle pairs on both bodies, rising to 42 and 84 by frame index 40. The predicted variant on the procedural body ended with a mean seam gap of 0.19 mm and 463 intersecting pairs. Under these assembly conditions a small gap cannot establish successful draping. The two selected examples do not estimate population performance.

The server-side sequence is `trace_generated_assembly.py`, `control_generated_assembly.py`, then `summarize_generated_assembly.py` in `scripts/`. See `reports/generated_assembly_pilot.csv` for the scalar measurements. Frame 0 follows the first integration step. The final intersection count uses the final state at native precision. The edit row carries its parent T2 status.

### Separating closure, contact and support

A triangle pair can touch along an intended seam. We therefore also counted intersecting pairs after excluding triangles sharing any vertex in the virtually stitched mesh. This conservative exclusion can hide nearby crossings. On rank 4 the reference first had two remaining pairs within a panel at frame 9, before gravity began at frame 40. The default and weightless runs agreed pointwise for the first 40 frames. During those frames 21 had at least one remaining pair. With gravity off and sewing compliance set to $10^8$, no such pair appeared in 121 frames, but the seams remained open by 156 mm on average.

The source pattern identified a strapless design with attachment labels unavailable in the generated representation. As a diagnostic we selected the free edges whose mean initial height exceeded the midpoint of each garment's vertical range. For each of the 50 selected vertices we recorded the height at frame 39 and prevented subsequent downward displacement below that level. This intervention uses knowledge of the garment class. It cannot establish performance under automatic placement.

With continuous support, the reference ended at frame 239 with zero nonadjacent intersecting pairs and a mean seam gap of 1.878 mm. Releasing the same support at frame 120 led to a fall, 139 such pairs and a smaller gap of 0.095 mm. Under continuous support the raw, equalized and predicted variants ended with 62, 75 and 73 pairs respectively. All three showed nonadjacent intersections in every one of the last 30 frames. In this example the predicted repair improved the two-dimensional T2 status from failure to warning without improving this three-dimensional outcome.
