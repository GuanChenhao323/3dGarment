# Generating individual edges and partners

[Generation protocol](atomic-edges.md) · [Training](../experiments/structure/atomic_edges.py) · [Integer program](../experiments/structure/decode_atomic.py) · [Blind inference and independent scoring](../experiments/structure/evaluate_atomic.py) · [Capacity test](atomic-capacity.md)

The [previous model](edge-contracts-results.md) had to choose entire patterns of sewn positions on each panel and groups of simultaneous stitches between panels. On 42 development designs with unfamiliar panel graphs, it produced 14 designs with too few panels and three with too many. On 15 more it selected the correct panel names but failed to predict the right total number of stitches. These errors motivated an output space where individual edges can appear and acquire partners independently of the rest of the boundary.

## A score shared by three feasible sets

One image predicts 490 edge states across 75 possible named panels. Each edge can be absent, present and free, or present and sewn. The training set of 10,000 images contains 734,308 actual edges and 301,662 stitches. From those stitches we obtain 2,318 distinct choices of two addresses, order and flip. Subdividing them by their observed operation labels gives 4,379 classes. The labels specify equality or a directed ease or gather, with separate bins for minimum and larger gathers.

For a position *i*, let *A*, *F* and *S* be its three logits. The score relative to an absent edge is *F − A* for a free edge. A stitch between *i* and *j* changes the two free edges to sewn, adding

$$
(S_i-F_i) + (S_j-F_j) + \tfrac12[\log p(t\mid i) + \log p(t\mid j)].
$$

Here each conditional probability normalizes the same stitch score over the alternatives incident at the specified position, including different orders and flips. We sum over operation classes before decoding. Each edge can receive at most one stitch. Present edges form a prefix with at least three positions per present panel. Action limits apply at compilation. The solver independently checks its objective on the assembled edge states and stitches. On 20 small instances with loops, a brute-force search agreed with all 60 optima across the three domains.

- **Bundles** requires the model to use a training mask for each panel and a training group of simultaneous connections for each panel pair.
- **Masks** allows new groups of connections under those same training masks.
- **Free** removes both restrictions. The maximum length of each named boundary and the set of allowed individual stitches still come from training. Free here describes the discrete search space. It does not imply unrestricted panel identities or freedom to connect a never-observed pair of addresses.

All three use one set of weights. Marginal and Shuffled are separate, matched fits in the Free domain. Marginal receives only the structural loss and emits modal instructions for reporting. Shuffled permutes training instructions within identical single stitches, changing 49,839 labels. Each model uses the same conditional medians. The archived Typed and Coupled models used different output heads.

## What happened when we released the restrictions?

All seven methods returned a valid discrete plan on each of 500 development images. The panel graph counts parallel and self joins. Order adds the cyclic order of sewn positions and flips. Contour also checks the arrangement of unsewn positions. Roles requires every operation and donor on one signed correspondence. Full adds the numerical test within 3 mm on the reference receivers. These results precede continuous drawing, projection and simulation.

| Model or feasible set | Both totals | Graph | Order | Contour | Roles | Full | Graph / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived Typed | 319 | 308 | 296 | 180 | 199 | 113 | 5 | 0 |
| Archived Coupled | 331 | 321 | 308 | 190 | 204 | 116 | 6 | 0 |
| Bundles | 318 | 307 | 292 | 172 | 178 | 109 | 5 | 0 |
| Masks | 276 | 244 | 215 | 126 | 151 | 98 | 2 | 0 |
| Free | 224 | 197 | 170 | 103 | 120 | 81 | 2 | 0 |
| Marginal | 220 | 197 | 181 | 114 | 104 | 70 | 3 | 0 |
| Shuffled | 206 | 174 | 157 | 103 | 67 | 52 | 2 | 0 |

![Nested feasible domains and panel and stitch count errors](../paper/atomic_edges.svg)

[Complete table](../reports/atomic_counts.csv) · [Paired comparisons](../reports/atomic_pairs.csv) · [Decision](../reports/atomic_gate.csv)

With identical network outputs, Free gained three panel graphs over Bundles and lost 113. The difference was −22.0 percentage points (95% interval −26.63 to −17.23, 10,000 resamples of 325 signed contour groups). It gained no exact contours and lost 69. All 28 changes in full programs were losses. On 111 unfamiliar contours graph matches fell from 33 to 13. On 42 unfamiliar graphs all three changes were losses. The higher objective available to a less constrained optimizer did not yield a better structure.

At equal output freedom, Free and Marginal each recovered 197 graphs, with 41 gains in each direction. Free recovered 16 full programs that Marginal missed and lost five (+2.2 points, +0.80 to +3.73). Against Shuffled, Free gained 32 and lost three (+5.8 points, +3.56 to +8.30). Neither comparison recovered a single full program on the 42. Both prespecified promotion criteria failed. These are single-seed development observations with multiple comparisons.

## What did the model invent?

[Output counts](../reports/atomic_changes.csv) · [Support at fixed serialization](../reports/atomic_coverage.csv)

In 272 images Free chose a within-panel pattern or a group of simultaneous stitches absent from the corresponding training list. Those 272 included 45 correct panel graphs, 24 correct signed orders, **zero complete discrete contours** and three full commands. The latter test ignores free-edge subdivision. On the 42, 28 outputs contained new local combinations. None of those 28 recovered the panel graph.

All 500 target panel sets fit the named size bounds. At unchanged names, indices and operand order, relaxing the group constraint made just one additional target representable, increasing coverage from 495 to 496. Relaxing the mask constraint added none. Four targets lacked an individual stitch. Free missed the sole newly available target. This corpus gives little opportunity to demonstrate added structural reach simply by removing a local dictionary.

## Where the 113 correct graphs went

The number of designs with all panel names correct was 383 in each of Bundles, Masks and Free. Their identities could change. In the [paired audit](../reports/atom_pair_effects.csv), **103 of 113 losses retained the correct panel roster in both outputs**. Among those 103, 89 had the wrong number of seams after relaxation. Another 14 had the right total with wrong connections. The remaining ten losses had a different panel set from the target in Free.

We [checked local choices](atomic-pairs.md) against combinations of two states at a time. Among Free outputs, 194 contained a pair of links between the same panels that never occurred together in training. On 126 designs the model used one link without another that had always accompanied it. These groups overlap on 112 designs. A missing individual state or combination of two boundary states is a separate violation. The [combined test](../reports/atom_pair_rules.csv) rejected 266 of the 272 new combinations, including 112 of 113 losses and **all three gains** versus Bundles. It also [excluded the sole additional target](../reports/atom_pair_support.csv). A new prediction after filtering is unknown. The [screen](../reports/atom_pair_gate.csv) gives no reason to adopt a hard filter.

Could dividing a continuous join into different numbers of edges account for the 89 count losses? This [post hoc check](../experiments/structure/inspect_atomic_runs.py) used the [synchronized run diagnostic](paired-runs.md), keeping all original grades. In 58 cases only multiplicities between already connected distinct panels changed. In the other 31 there was also a change to neighbors or self joins. Of the 89, 63 had too few stitches. Contracting contiguous pairs in the same sewing orientation recovered ten signed orders when free positions were ignored, and zero contours with free positions retained. Eight of those ten reference designs contained at least one merged run with different operations, donor panels or amounts. This is a design-level overlap. It does not localize the conflicting operation to the subdivision that caused the mismatch. [Run audit](../reports/atom_runs.csv)

## Can the right instructions be expressed?

The [capacity diagnostic](atomic-capacity.md) uses reference answers and allows either order of the two stored operands while preserving addresses, flips and physical donors. It reconstructs a single simultaneous witness and checks it with the independent ordered evaluator. This definition differs from exact serialization above. It is stricter about names and positions than the autonomous relabeling metrics.

| Fixed addresses | Prior vocabulary | Individual stitches | Added | Lost | Selected by Free |
|---|---:|---:|---:|---:|---:|
| Structure, 500 | 495 | 496 | 1 | 0 | 83 |
| Operation kinds, 500 | 488 | 489 | 1 | 0 | 70 |
| Directed roles, 500 | 486 | 487 | 1 | 0 | 70 |
| Full commands, 500 | 171 | 171 | 2 | 2 | 53 |
| Structure, 42 | 40 | 40 | 0 | 0 | 1 |
| Directed roles, 42 | 36 | 36 | 0 | 0 | 0 |
| Full commands, 42 | 3 | 3 | 0 | 0 | 0 |

[All stages](../reports/atomic_limits.csv) · [Former exclusions under rotation and relabeling](../reports/atomic_exclusions.csv) · [Witness search](../experiments/structure/atomic_capacity.py)

The 413 fixed-address structural misses with available witnesses far outnumbered the four exclusions. For numerical commands, pooling median amounts over all neighboring contexts added two complete solutions and lost two. Even the unchanged count therefore conceals a trade-off. Preserve context when estimating amounts.

## Decision

Keep the joint structure of parallel seams as a modeling target. [Wang et al.](https://arxiv.org/html/2607.21213v1) condition fine correspondence on coarse connectivity and semantic labels inferred from supplied panels. Our model must also infer which panels and edges exist. This comparison motivates learning which segments belong to a shared join before assigning individual commands. In particular, an image can support a connection between two panels while leaving the number and boundaries of its segments ambiguous. The experiment does not establish that an explicit count predictor would resolve that ambiguity. The next test should separate partner selection from within-join segmentation, keep different instructions on adjacent segments and evaluate whether an independent drawing can use the resulting addresses.

## Reproduction

Use the six-argument array and CPU environment in the [server instructions](heldout-choice-replay.md#commands-on-the-research-server). Keep the original feature blocks, Typed fits and proposals, training graph catalog and [Coupled archives](edge-contracts-results.md) available. For a fresh fit use private output directories with no new study receipts. Run each stage first with `--first`, then without it. Omit `--published` for new runs. Existing fit receipts verify stored weights and skip completed training. The generation stage uses no development targets. Later stages use the paired geometry, the independent declarations or both.

```bash
s=experiments/structure
"${cpu[@]}" "$s/atomic_edges.py" "${args[@]}" --first
"${cpu[@]}" "$s/atomic_edges.py" "${args[@]}"
"${cpu[@]}" "$s/evaluate_atomic.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_atomic.py" "${args[@]}" grade --refs "$refs" --published
"${cpu[@]}" "$s/atomic_capacity.py" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/audit_atomic_pairs.py" "$star" "$paired" --published
"${cpu[@]}" "$s/inspect_atomic_runs.py" "$star" "$paired" "$refs" --published
```

Generate the figure from the aggregate tables with `python -B -m experiments.structure.plot_atomic`. Both reference-assisted searches and image-only generation use the development cohort. No E1 image or material from the reserved paired test enters this study.

Receipt prefixes in order were `79a4c519`, `000618e3`, `d67f0782`, `e708f539`, `d67a603f`, `f224598d` and `9ba120a6`. The first grading pilot tried to unpack a program record with extra fields as a geometry triple. It stopped before producing any grades. [The reader correction](https://github.com/GuanChenhao323/3dGarment/commit/0adf5eba) verifies the panel sizes, ordered operands and flips across both views before using the paired geometry. The original generation archive remained sealed.

The last two post hoc checks pin the exact study receipts. For a clean reconstruction of those receipts use commit `77fd6eca` for the two generation calls (pilot and all), then the current reader for grading. Training code and generation criteria were unchanged. A new training run can produce a different serialized checkpoint hash. In that case the study can be graded in its own workspace, but the two post hoc checks are specific to the archived run.
