# Correct cyclic structure can coexist with misplaced seams

[Study design](curve-spans.md) frozen with the predictor in 268d0d46. Each adapter receives the correct two counts on 16 previously inspected external front views. All split methods use the same three-panel layout learned from planar edits, the widest panel as the hub and a budget of two new vertices. The family choice is privileged. This is an exploratory diagnosis of one layout.

![Two extra cuts and the seam correspondence results](../paper/curve_spans.svg)

## Equal-budget comparison

The [per-method totals](../reports/curve_span_scores.csv) count joins under the original assignment. Each row has 64 reference joins per arm. Panel matching uses the uncut drawing throughout. The edge assignment is recomputed after subdivision. A join counts if the two predicted edges map to the partners of a reference stitch. The original metric has no distance limit.

| Selector | Geometry | Program | Passed T1, Geometry / Program |
|---|---:|---:|---:|
| Raw | 3 | 9 | 16 / 16 |
| Edited, no subdivision | 8 | 8 | 16 / 16 |
| Uniform | 9 | 7 | 16 / 15 |
| Longest | 8 | 4 | 16 / 16 |
| Midpoint | 1 | 1 | 16 / 16 |
| Adaptive | 9 | 5 | 16 / 16 |
| Length | 3 | 6 | 16 / 16 |

The [paired comparison](../reports/curve_span_pairs.csv) of Adaptive against Uniform gives three wins, four losses and nine ties for Geometry. Program has two wins, four losses and ten ties. Against Raw, Adaptive gains six joins on Geometry and loses four on Program. No method recovers all four joins on a design. Adaptive fails the advancement criterion.

All five split conditions realize the prescribed gap graph in every drawing. This is a check on construction. Restricting the original curve parameter preserves lines, quadratic and cubic Béziers, and circular arcs. Checking 17 positions per subcurve gave at most 0.000001 mm sampled deviation after rounding the maximum up to nanometers. A T1 failure remains possible after an exact restriction because the checker also sees segment boundaries.

Two further checks expose the limits of the original score.

* Among 64 Adaptive cuts, zero add a previously uncovered reference endpoint at 10 mm. The result stays zero at 5 and 20 mm. Only one Midpoint cut in Geometry adds a hit. We credit each reference endpoint once, removing endpoints already within the chosen radius of an old vertex. The set of eligible reference endpoints changes with radius.
* Applying an additional 20 mm cutoff to the symmetric mean Chamfer cost of **each matched edge** leaves zero correct joins in every row. The original matching without this filter is still the primary comparison. An edge can be the cheapest available partner and still be far from the reference.

## Can any subdivision work on these outlines?

The following diagnostics were added after the comparison. They have reference access and are excluded from the predictive ranking. They test endpoint proximity, a different criterion from mean Chamfer distance.

For one reference join, measure the distance from each of its four endpoints to the continuous generated boundary of its assigned panel after centroid alignment. A necessary condition for localizing the join to radius *r* is that all four distances are at most *r*. This lets each endpoint use any point on the curve, with unlimited splits, and drops ordering, uniqueness and seam-rule constraints. It gives an optimistic ceiling under this alignment. It does not bound arbitrary deformation or other scoring metrics.

The [continuous check](../scripts/bound_curve_spans.py) interpolates each curve with *n* equal parameter steps. If the second derivative norm is bounded by *M*, linear interpolation error is at most *M* / (8 *n*²). We use zero for lines, degree times degree minus one times the largest second control difference for Béziers, and radius times squared sweep for arcs. Choose *n* for at most 0.01 mm error. Project endpoints onto line segments. Bracket the possible count by subtracting and adding this error to the radius. Both sides agree throughout the [released bounds](../reports/curve_bound_scores.csv).

Even with the best of all six panel assignments and independent rotations by multiples of 90 degrees and reflections on each panel, neither arm reaches a single join at 20 mm. All four joins share one assignment and one orientation per panel. At 50 mm this relaxation allows at most two Geometry joins and one Program join out of 64. Under the original panel assignment both stay at zero at 50 mm.

### Independent numerical check and scale

A [second implementation](../scripts/audit_span_scale.py) reads the curve endpoints directly, samples curves using a speed bound that keeps successive samples at most 0.5 mm apart, and queries a nearest-neighbor tree. The sample minimum can exceed the continuous minimum by at most 0.25 mm. It reproduces the native counts and recovers all 64 joins when the references are compared with themselves. Maximum differences between the two native distance calculations were at most 0.010 mm and 0.026 mm for Geometry and Program.

[Reference-assisted scale checks](../reports/curve_scale_scores.csv) retain the best permutation and panel symmetries. Each cell gives the total possible joins, summed over 16 designs. The first adjustment matches total panel area using one uniform factor. The second separately matches the width and height of each assigned panel about its centroid. These are specific diagnostic transformations, not optimizations over every scale.

| Alignment | Geometry at 20 mm | Program at 20 mm | Geometry at 50 mm | Program at 50 mm |
|---|---:|---:|---:|---:|
| Native | 0 | 0 | 2 | 1 |
| Total area supplied | 1 | 1 | 5 | 5 |
| Per-panel width and height supplied | 4 | 5 | 24 | 21 |

None of these conditions covers all four joins on one design even at 50 mm. Size accounts for part of the discrepancy. The remaining differences persist when these dimensions are supplied.

### Could the training edits supply the missing geometry?

We also gave a [retrieval diagnostic](../reports/curve_library_scores.csv) access to all 191 training edits and the external references. For each design, maximize hits over a single candidate and all 24 one-to-one join permutations. Compare actual seam endpoints on both sides, allowing reversal and side exchange. Even shared panel identity and orientation can vary between joins in this optimistic check. A hit here is easier than retrieving a coherent garment with those joins. This diagnostic uses the candidate's existing endpoints, unlike the unlimited subdivision analysis above.

At 20 mm the best total is zero at native size, zero with independent square symmetries, zero after matching total area and four joins after matching per-panel width and height with symmetries. Only two references have any hit in the last condition. No candidate recovers every join at this radius. Use the edits for topological supervision only until geometric transfer is independently demonstrated.

## Research decision

Stop optimizing pair scores on these frozen outlines. Preserve the whole-edge solver in the reserved comparison. A future generator needs a mechanism for predicting seam landmarks together with the surrounding boundary. The contribution to test is whether the associated drafting instructions improve independently measured construction quality while preserving shape and coverage.

[Cao et al.](https://arxiv.org/html/2601.17740v1) already predict boundary and endpoint fields. Their [official code](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields) includes extraction, stitch inference and draping. [PatternGSL](https://arxiv.org/html/2606.24564v1) already generates explicit panels and stitching structure from images. [Wang et al.](https://arxiv.org/abs/2607.21213) recover panel adjacency and seam correspondences given the pattern geometry. [Towards automatic digital garment assembly](https://arxiv.org/abs/2610.20651) addresses ordered segment correspondences, stitch types and assembly from vector patterns. The existence of an endpoint predictor, a structured language, or an assembly stage alone is insufficient as a novelty claim.

## Reproduction

Use the private [jacket study](jacket-counts.md#reproduction) with its completed inputs, training edits and learned pair weights. The study stores curve parameters, original edge addresses, selected partners, reference IDs, and the numerical diagnostics on the server. Only numerical summaries and source code leave the machine. Each stage checks its pilot against the full run. Skip stages with sealed output.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
for flag in --first ""; do
  python -B scripts/predict_curve_spans.py "$External" ${flag}
done
for stage in grade_curve_spans bound_curve_spans audit_span_scale bound_edited_library; do
  for flag in --first ""; do
    python -B scripts/$stage.py "$External" "$Original" "$Grade" ${flag}
  done
done
python -B scripts/plot_curve_spans.py
python -B -m pytest -q -p no:cacheprovider tests/test_curve_span_search.py tests/test_grade_curve_spans.py tests/test_bound_curve_spans.py tests/test_edited_library.py tests/test_span_reports.py
```
