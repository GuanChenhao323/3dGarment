# Where panel identity fails even with the correct sewing plan

[Exact-plan study](exact-witness-results.md) · [Size and shape protocol](witness-dimensions.md) · [Scores](../reports/dimensions_scores.csv) · [Overlap](../reports/refsplit_interaction.csv)

![Effect of providing dimensions and instructions, followed by reference label audit](../paper/witness_dimensions.svg)

The [full vocabulary](local-recombination-results.md) can express all 42 development panel graphs absent from training and 40 of their signed contours with the target available. We bypassed selection by supplying the full signed structure on every image, including panel order, boundary counts, stitch partners and flips. The model still drew the geometry. This is a diagnostic with access to the answer. The [image-only Program comparison](cumulative-margin-results.md) remains at zero complete matches on the 42 novel designs.

## Size versus shape

We replayed frozen drawings from [the closure study](witness-closure.md). For the geometry substitutions, size means the sum of analytic edge lengths around a panel. Normalized shape includes relative edge sizes, orientation, curves and aspect. The full-geometry control replaces the entire outline at each supplied address. No arm forces the independent geometric assignment to follow these addresses. Counts below precede final solving.

| Supplied information | Complete, novel | Cut failures | IoU | Stitch F1 | Above 3 mm at supplied addresses | Complete, familiar |
|---|---:|---:|---:|---:|---:|---:|
| Plan | 5 | 23 | .697 | .711 | 557 | 3 |
| Plan + declared requests before closure | 4 | 25 | .700 | .765 | 102 | 3 |
| Total perimeter | 6 | 23 | .697 | .725 | 561 | 3 |
| Per-panel size | 7 | 23 | .743 | .777 | 1,384 | 2 |
| Rotated size corrections | 3 | 23 | .696 | .578 | 1,653 | 2 |
| Perimeter ordering | 8 | 23 | .703 | .746 | 1,290 | 6 |
| Normalized shape | 6 | 16 | .799 | .799 | 1,356 | 6 |
| Both size and shape | 42 | 14 | 1.000 | 1.000 | 95 | 42 |

Each stratum has 42 designs. The other columns refer to the novel group and all 2,194 supplied joins. The familiar controls were paired on counts imperfectly and have 2,080 joins. Generalization outside the underlying component library remains untested. The [earlier scale study](contour-dimensions-results.md) used sampled contours on autonomously selected exact plans. Here the intervention also exchanges normalized shape and evaluates actual curves and source declarations.

On novel plans, access to true per-panel sizes gained five complete assignments and lost three. Access to normalized shapes gained three and lost two. Thirty cases failed all of the original, Size and Shape arms. On the matched familiar controls 35 failed all three. In this restricted two-factor intervention, those cases recovered only with both inputs. This cannot rule out other ways to repair them. Independent per-panel rescaling also broke many previously close seam relations. Neither scale nor shape cleared the predefined threshold.

Correct declarations at construction time reduced the directed failure count from 557 to 102 and increased matched stitches from 1,566 to 1,683. They gained one complete drawing and lost two. Earlier projection can improve individual joins while leaving the whole-plan correspondence unresolved. The 95 failures even under full geometry prompted the [reference audit](harvest-roundtrip-results.md).

The initial 37 unmatched novel drawings all lost panel incidence under centered Chamfer assignment. Of these, 31 had more than two changed panel addresses. Among 39 unmatched familiar drawings, 38 lost incidence and one failed only at edge assignment. This motivates measuring the smallest set of offending rows rather than relying on a count of reassigned panels.

## How local is the failure?

In the [minimum substitution experiment](assignment-substitution.md), a binary variable replaces one generated outline by its intended reference at the same address. This is a diagnosis of the supplied assignment. It permits complete use of target geometry on selected panels. We use dual feasibility of the linear assignment to find the smallest number of such changes that make the intended panel permutation optimal. We also require correct sewn-edge indices inside those intended pairs. Ties still go through the ordinary evaluator.

| Initially incomplete, predicted requests | Novel | Matched familiar |
|---|---:|---:|
| Designs | 37 | 39 |
| Panel-only minimum at most two | 19 | 14 |
| Panel and edge minimum at most two | 18 | 13 |
| Complete after those small substitutions | 13 | 8 |
| Complete after substitutions at any minimum size | 22 | 17 |
| Also T1 valid | 11 | 11 |
| Complete if ranked by largest true panel error at same budget | 4 | 0 |
| Complete if ranked by predicted excess length at same budget | 0 | 2 |

The minimum sizes for the 37 novel designs were zero on one design, one on nine, two on eight, three or four on twelve and five or more on seven. These counts are specific to the intended assignment, allowed substitutions and sewn indices. They cannot bound the cost of arbitrary continuous adjustments. Among the 38 misses after supplying declarations before closure, the corresponding solution restored 22 matches, 17 with at most two replacements. The 39 familiar misses with declarations recovered 21 and ten, respectively.

[Substitution counts](../reports/subpanel_counts.csv) · [Size distribution](../reports/subpanel_sizes.csv)

On the 37 cases the minimum solutions used 112 reference panels in total. Even though 22 recovered their matches, directed errors rose from 513 to 715. With the same per-design substitution counts, picking panels by the largest incident excess on the emitted requests recovered zero matches. This rules out that selection signal on its own in this test. The registered two-panel threshold required 19 recovered matches. It missed by six. The next geometry model should account for competing assignments across the whole drawing and the relation to neighboring panels.

## Why an optimal intended assignment may still lose

We [independently rescored the minimum solutions](assignment-ties.md) through the unmodified matching code. All recovered counts were identical. In all 15 residual novel failures with predicted requests, every switched row moved between targets at centered sampled Chamfer distance at most 1e-8 mm. The intended and selected assignment costs agreed within that tolerance. This is a geometric ambiguity at the evaluator's resolution. Position in a garment and seam roles may distinguish two panels with indistinguishable outlines.

As a sensitivity check we required a preference for the intended assignment against distinct targets during the substitution optimization. The matcher still received its original costs. The margin increased the budget from 112 to 132 copies across the 37 cases, recovering three additional complete matches. The remaining 12 misses all exchanged indistinguishable target panels. On the 39 matched familiar misses, the corresponding budget rose from 136 to 155 copies with three gains and three losses. [All tie checks](../reports/subties_scores.csv) include the separate Declared condition.

This ambiguity concerns **the drawings after privileged substitution**. Only one of the original 37 misses allowed the intended assignment to be optimal with zero substitutions. Thus the ties do not account for the initial failure rate. For the next learning test, penalize assignments that confuse distinguishable panels while allowing multiple equivalent labels for identical centered outlines. Continue to evaluate original and corrected coordinates with the original independent matcher. Monitor seam and cut failures jointly.

## Replay

Start from the [exact-plan study](exact-witness-results.md#replay) including its pre-closure declarations and matched controls. Use its CPU setup, `twice` function and private development paths. Each experiment pilots two pairs and then recomputes the pilot within the full 42 pairs. The three generation commands below are for a fresh directory.

```bash
twice scripts/witness_dimensions.py "$star" "$paired" "$refs"
twice scripts/assignment_substitution.py "$star" "$paired" "$refs"
twice scripts/assignment_ties.py "$star" "$paired" "$refs"
```

On the completed archive check the rows and published summaries. The figure also uses the [reference audit](harvest-roundtrip-results.md#reproduction).

```bash
for task in witness_dimensions assignment_substitution assignment_ties
do
    "${cpu[@]}" scripts/"$task".py "$star" "$paired" "$refs" --published
done
"${cpu[@]}" scripts/plot_witness_dimensions.py
git diff --exit-code -- paper/witness_dimensions.svg
```

Full manifest prefixes are `436f0a2e`, `dc472bac` and `1d0a44eb`, respectively. The 84 private rows for each experiment retain sampled choices, input digests and checks. No source geometry is published.
