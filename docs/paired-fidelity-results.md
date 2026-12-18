# When does a generated instruction protect the original drawing?

[Paired protocol](paired-fidelity.md) · [Polygon audit](paired-outline-integral.md) · [Original development comparison](paired8-results.md)

The same 500 input images were used throughout. Geometry and Program each generated their own panels and seams. Emitted executes Program's instructions. Equal tries to equalize each pair. Procedure retrieves instructions by predicted address from 10,000 training designs. The independent checker transfers target requests using geometric matches. T2 can pass with an incomplete correspondence. Verification additionally requires complete stable matches, directed residuals within tolerance and the cutting check. Rejections count as failures with zero fidelity. This is a development analysis after inspecting the marginal results, separate from the reserved comparison.

## Changes on the same input

A gain means that Emitted passes T2 and the control fails. A loss reverses that outcome. Preserved means both mean panel IoU and stitch F1 are at least as high as on the control, at the archived precision of one millionth. We did not introduce a tolerance for small declines.

| Control | T2 gains | T2 losses | Gains preserving both | Gains also verified | Gains preserving both and verified |
|---|---:|---:|---:|---:|---:|
| Geometry raw | 37 | 9 | 25 | 25 | 18 |
| Geometry Equal | 31 | 25 | 17 | 23 | 13 |
| Geometry Procedure | 19 | 20 | 11 | 12 | 9 |
| Program raw | 27 | 2 | 13 | 18 | 8 |
| Program Equal | 22 | 10 | 7 | 19 | 5 |
| Program Procedure | 7 | 3 | 4 | 4 | 1 |

None of the gains in these six contrasts came from a rejected control. Against raw Geometry the 37 gains contributed +0.00920 to the full-cohort mean F1 difference. The nine losses contributed −0.00311, the 71 shared passes −0.00152 and the 383 shared failures −0.02839. These contributions sum to −0.02382. The aggregate F1 decline therefore conceals a positive contribution from the gains. The 48 pairs with at least one generation rejection contributed −0.01104 across the four categories. This overlapping breakdown cannot be added to the previous four terms.

Against Equal on the same Program drawing, all 22 gains retained the identical F1. All 15 fidelity declines in that group were decreases in panel IoU. In the reverse direction, eight of the ten T2 losses had neither fidelity metric lower for Equal, and one verified for Equal. The [event table](../reports/paired_fidelity_events.csv) records differences as sums in millionths, always Emitted minus control for these comparisons. Columns describing the winning design instead refer to whichever side passed on a discordant pair. On fixed drawings a change in F1 can result from geometric rematching even when all stitch indices remain the same. F1 ignores the flip flag.

## Common thresholds across methods

![Sensitivity of paired T2 outcomes to IoU and F1 requirements](../paper/paired_fidelity.svg)

At each minimum IoU and F1, we count inputs satisfying both floors and T2. We partition the entire unit square at observed scores and count passing designs in each rectangle. The displayed uniform grid is only a visualization. A design passing T2 contributes a rectangle of area IoU × F1. Summing these areas reproduces the integrated counts, including images on which both methods originally passed. The following differences average the net count over the unit square and divide by 500. The paired 95% intervals resample designs 10,000 times with seed 1212.

| Control | Area ahead | Area behind | Mean difference in percentage points | Paired interval |
|---|---:|---:|---:|---:|
| Geometry raw | 94.51% | 2.32% | +4.10 | +2.07 to +6.23 |
| Geometry Equal | 95.06% | 1.84% | +1.66 | −0.57 to +3.94 |
| Geometry Procedure | 17.55% | 70.82% | −0.17 | −2.06 to +1.67 |
| Program raw | 96.57% | 0.00% | +3.86 | +2.35 to +5.48 |
| Program Equal | 95.85% | 0.99% | +2.66 | +1.03 to +4.40 |
| Program Procedure | 93.02% | 0.00% | +0.64 | −0.33 to +1.66 |

The remaining area is tied. Uniform area does not represent how often a designer chooses a particular requirement. It can favor a small positive difference over a large region even when the paired interval includes zero. We find no convincing advantage over the trained lookup. The [area table](../reports/paired_fidelity_area.csv) uses integer units of 10⁻¹² for areas and integrals. A verified drawing necessarily has perfect stitch F1 under this definition, so the verification sweep effectively varies IoU alone. The [grid](../reports/paired_fidelity_grid.csv) gives sampled T2 and verification differences.

## Avoiding damage and actively repairing a drawing

We revisited all 32 inputs where Emitted and Equal differed on T2 on the same Program drawing. The exact vertex coordinates from both projections were archived before grading. We reproduced the original 2 mm raster IoU and stitch F1 for all three states, including Raw.

For each centroid-aligned outline pair we integrate intersections and unions of the sampled straight segments. Between successive vertex and intersection heights, the ordering of active edges is constant and each interior width is linear. Its midpoint value times the slab height gives its integral. Even–odd filling includes self-crossings. Integrating on the other axis changed IoU by at most 2.4 × 10⁻¹⁴. This tests raster error on the existing polygonal approximation. Curved edges are still discretized.

Of the 22 gains, 15 lost raster IoU, and 14 of those still lost IoU after integration and fixing Raw's panel assignment. All 14 verified for Emitted. No panel assignment changed on any gain. Their mean integrated IoU difference against Equal was −0.00272. These 14 account for a real difference in overlapping area under the chosen alignment, but the source of the difference matters.

| Group | Designs | Emitted left Raw unchanged | Raw passed T2 | Raw verified | Emitted verified |
|---|---:|---:|---:|---:|---:|
| All T2 gains vs Equal | 22 | 16 | 16 | 15 | 19 |
| Persistent IoU drops among gains | 14 | 10 | 10 | 10 | 14 |
| T2 losses vs Equal | 10 | 3 | 2 | 0 | 0 |

The [motion check](../reports/outline_rollback_counts.csv) distinguishes avoiding a damaging equalization from actual repair. In 16 of 22 gains Emitted made **no movement at all**. Equal changed those already passing drawings and lost T2. In the other six gains Emitted moved a failing raw drawing to a T2 pass, and four verified. This partition applies only to wins against Equal. Across all images Emitted gained 27 and lost two T2 passes against its own raw drawing.

Among the 14 persistent drops, ten involved zero movement under Emitted. Equal improved their overlap while spoiling their seam check. On the other four, restoring the raw drawing would forfeit T2 on every one. Three would regain at least Equal's IoU. None of the 14 recovers both verification and Equal's IoU simply by reverting to Raw. Reducing displacement cannot address the ten stationary cases. A projection seeking higher overlap there would need a direction of shape improvement that preserves the already satisfied relations. Access to the evaluation reference would invalidate that test.

[Overlap signs and scales](../reports/outline_integral_scores.csv) · [Panels touching non-equality requests](../reports/outline_integral_effects.csv). The latter assigns a whole panel to the touched group whenever it contains an endpoint of a predicted ease or gather. Its sums are in millionths of average panel IoU or micrometres of mean Chamfer distance. This grouping describes where the difference appears without assigning it to individual operations.

## Reproduction

Use the environment and completed archives from the [8B development study](paired8-results.md#reproduction) and the existing private study root `star` from the [structural experiments](typed-links-results.md#replay). Here `Large` contains the two 8B training runs and `Draw` points to the canonical projection input archive. Run the first three commands with `twice` only on a fresh output tree. To verify existing archives, set the variables and use the last four commands.

```bash
Draw="$Large/address_65cde9b2/canonical_fd036c34/inputs/generated"
a=("$Validation" "$Lookup" "$Continuation" "$star")
b=("$star" "$Large/paired" "$Validation" "$Draw" "$Refs")
twice scripts/paired_fidelity.py "${a[@]}"
twice scripts/integrate_paired_outlines.py "${b[@]}"
twice scripts/bound_outline_rollback.py "$star" "$Draw"
"$py" -B scripts/paired_fidelity.py "${a[@]}" --published
"$py" -B scripts/integrate_paired_outlines.py "${b[@]}" --published
"$py" -B scripts/bound_outline_rollback.py "$star" "$Draw" --published
"$py" -B scripts/plot_paired_fidelity.py
```

The [log](../reports/daily/2026-12-18.md) records pilot and complete receipts. No raw predictions, images, per-design scores or shared data are published.
