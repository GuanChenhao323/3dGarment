# What changes when two joined panels are drawn together?

**Cross-panel covariance changed which seams matched, but added no verified design over the matched single-panel control.** In a separate check, equivalent encodings could break reference self-matches. The two alternative sampling origins tested on archived 8B generations left every verified outcome unchanged. All studies below use development designs. The original independent evaluator and reserved E1 experiment are unchanged.

## Isolating the paired constraint

Of the 30 panel graphs recovered by [regional training](interface-results.md), 23 had incomplete matches where every graph-preserving assignment cost more than the independent shape optimum. The predicted panel names agreed in order with one minimum-cost graph-preserving assignment in [21 of these 23](../reports/ring_identity.csv). Names enter this retrospective diagnostic only. The drawing intervention must still establish correspondence from geometry.

The [fixed comparison](paired-contour-prior.md) used 10,000 training designs. A key describes the two ordered boundary masks and the indices, order and direction of at least two shared stitches. The fit retained 169 groups with 46,393 training pairs. Each group defines a Gaussian model of centered vertex coordinates. Along a principal direction the target is the projected group mean and the penalty weight is the inverse of the corresponding variance plus 9 mm². The observation variance is 100 mm². Separate zeros the off-diagonal blocks between panels. Paired retains them. Both use the same examples, marginal moments, pair selection, initial image-conditioned Vertical drawings, predicted requests and solver. Serialization can still convey drafting conventions.

The model affected 1,926 pairs on 460 drawings. After restoring panel centers and applying differential seam closure, each arm limited its first correction and final projection separately to 10 mm in vertex L1 distance. The [largest total movement](../reports/ring_motion.csv) reached 20 mm. This makes Separate the most direct test of the cross-panel terms. Original keeps its archived drawing and solve.

| Method | Complete | T2 | Strict | Verified | Joint | T1 failures | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 187 | 180 | 120 | 116 | 60 | 70 | .7423 | .7681 |
| Separate | 191 | 180 | 123 | 119 | 60 | 61 | .7447 | .7656 |
| Paired | 191 | 178 | 123 | 119 | 60 | 60 | .7451 | .7712 |

[Scores for all subsets](../reports/ring_scores.csv) retain every input. All 500 drawings were valid in each arm. T2 allows partial correspondence. Strict requires complete initial correspondence as well. Verification adds cutting validity, directed tolerances and stable rematching. Joint also requires recovering the reference instructions and satisfying the model's requests.

* Against Separate, Paired gained four complete drawings and lost four. In [all eight cases](../reports/ring_transitions.csv) the complete arm still failed T2. The two methods verified exactly the same 119 designs and passed Joint on the same 60. Mean IoU rose by .000331 and stitch F1 by .005528. The latter's 95% interval under contour-group resampling spans −.000789 to +.012023.
* Against Original, Paired gained ten complete drawings and lost six. Six of the gains failed T2, three verified but failed Joint, and one passed Joint. One lost drawing had also passed Joint. The net verification difference of +0.6 percentage points has a [paired design interval](../reports/ring_pairs.csv) of −0.2 to +1.6 points and a contour-group interval of −0.21 to +1.56 (10,000 replicates, seed 1212).
* In the 23 panel conflicts Paired restored one complete assignment. It failed T2. In [36 same-side sleeve pairs](../reports/ring_sleeves.csv), median front-to-back outline distance fell from 4.270 to 3.500 mm, compared with 4.104 for Separate and 1.266 in the references. Swapping the intended partners cost less in 19, 15 and 16 pairs for Original, Paired and Separate respectively. This is a selected diagnostic.
* On 111 previously unseen signed contours the three arms each verified six designs. None achieved any complete correspondence on the 42 novel panel multigraphs. The [adoption conditions](../reports/ring_gate.csv) failed. We retain the earlier control.

## Can the evaluator recognize the same drawing?

The independent matcher centers each panel, samples its perimeter at approximately 2 mm intervals and minimizes the sum of outline Chamfer costs. Two close contours can trade places if the locations of discrete samples change. We used two controls to measure that sensitivity.

1. In the [phase test](panel-phase.md) on the 30 graph gains, a shift of a quarter, half or three quarters of one sampling step on the reference side changed at least one panel assignment for [19 generated drawings](../reports/panel_phase.csv). The same six had full correspondence throughout. Even with identical reference geometry on both sides, a half-step shift lost 19 complete matches.
2. In the [cyclic test](cyclic-reindex.md) we moved the first edge of every predicted panel forward one place, preserving geometry, roles, allowances, directions and stitch endpoints. Under self-comparison, complete matches fell from 500 to 392 and matched stitches from 14,266 to 13,730. Among the other 470 designs outside the original selection, 96 also lost completeness. Choosing the lexicographically first cyclic sequence of vertices independently on both sides for panel sampling restored [all 500](../reports/cyclic_reindex.csv). On the 30 generated drawings, the three counts were six, six and nine. This control only establishes invariance to the tested change in numbering. It gives no guarantee for changed shapes, subdivisions or near symmetries.

## Does the 8B comparison depend on sampling?

![Reference identity and development sensitivity](../paper/sampling_audit.svg)

We replayed the [paired 8B study](paired8-results.md) under the [sensitivity protocol](paired-sampling.md). All 500 development images remained in the denominator, including 26 rejected Geometry and 32 rejected Program outputs. We restored the saved solver coordinates and checked their movement limits. Only the panel assignment saw the alternative indexing. The edge matcher used the original addresses. The original links were checked per design. No sample received a choice of origin. Procedure applies the training lookup to Geometry drawings. Program uses its own drawing and emitted instructions.

| Sampling | Complete Geometry / Program | T2 raw / Procedure / Program | Strict raw / Procedure / Program | Verified raw / Procedure / Program |
|---|---:|---:|---:|---:|
| Original | 141 / 126 | 80 / 109 / 108 | 64 / 81 / 78 | 59 / 76 / 76 |
| Next generated edge | 139 / 128 | 80 / 109 / 108 | 64 / 81 / 78 | 59 / 76 / 76 |
| Canonical on both sides | 142 / 132 | 80 / 109 / 109 | 64 / 81 / 78 | 59 / 76 / 76 |

Under the canonical start, [132 Program drawings](../reports/sampling_scores.csv) changed panel assignment and 120 changed stitch transfer. Six additional drawings achieved complete correspondence. [Only one T2 decision changed](../reports/sampling_changes.csv), a gain for Program. All Strict and Verified decisions stayed fixed per image under both perturbations.

Program gained 37 T2 passes and lost nine against raw Geometry at the original and next origins (+5.6 points, 95% paired bootstrap interval +3.0 to +8.2). At the canonical start it gained 38 and lost nine (+5.8, +3.2 to +8.4). Against Procedure, Program's T2 difference went from −1 design to zero. For verification, each method succeeded on 15 images missed by the other, with 61 shared successes. The [paired difference](../reports/sampling_pairs.csv) remained 0.0 points (−2.2 to +2.0, 2,000 replicates, seed zero). These descriptive intervals follow the sensitivity replay. The original study retains its published estimates.

The lead over raw geometry survives these two perturbations. Neither result establishes superiority over the lookup. A different origin alone cannot explain the verification tie. The [same-drawing analysis](paired-policy-disagreement.md) isolates instruction effects. Future comparisons should require gains over the training lookup on complete, independently verified drawings and report the nonmodal gathers separately. Keep the original protocol for E1.

## Replay

Start in the research checkout. Use the variables and `twice` function from [the common setup](typed-links-results.md#replay), including the private study root, references and training paths. The [regional study](interface-results.md#reproduction) and [8B grade](paired-strict-results.md) must be available. Keep generation and reference scoring separate. The first block writes new private archives and requires fresh output directories. The last block verifies existing archives and the public summaries. Use one numerical thread per worker.

```bash
export CUDA_VISIBLE_DEVICES=""
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
a="$z/address_65cde9b2/canonical_fd036c34"
draw="$a/inputs/generated"
lookup="$a/grade/generated"
twice scripts/paired_contour_prior.py "$star" --paired "$paired"
twice scripts/paired_contour_prior.py "$star"
twice scripts/grade_paired_contour_prior.py "$star" "$paired" "$refs"
twice scripts/panel_phase.py "$star" "$paired" "$refs"
twice scripts/audit_cyclic_reindex.py "$star" "$paired" "$refs"
twice scripts/trace_contour_matches.py "$star"
twice scripts/paired_sampling.py "$val" "$refs" "$draw" "$lookup" "$star"
```

```bash
for task in grade_paired_contour_prior panel_phase audit_cyclic_reindex
do
  nice -n19 "$py" -B "scripts/$task.py" "$star" "$paired" "$refs" --published
done
nice -n19 "$py" -B scripts/trace_contour_matches.py "$star" --published
nice -n19 "$py" -B scripts/paired_sampling.py "$val" "$refs" "$draw" "$lookup" "$star" --published
"$py" -B scripts/plot_sampling_audit.py
```

The 128-design fit pilot exercised loading and empty-model handling. No key reached the minimum support of 64. The full fit and the 16-design drawing pilot exercised positive groups before full drawing. The 8B pilot covered ranks 1–8. Per-design records remain private. The [research log](../reports/daily/2026-12-18.md) records checksums and earlier runs.
