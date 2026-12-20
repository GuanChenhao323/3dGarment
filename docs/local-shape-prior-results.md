# A local shape prior reduces cutting failures on generated outlines

[Initial drawing protocol](local-shape-prior.md) · [Execution protocol](local-shape-execution.md) · [Initial counts](../reports/shapeprior_counts.csv) · [Paired effects](../reports/shapeprior_effects.csv) · [First failures](../reports/shapeprior_stages.csv)

## What changed in the generator?

Each of the 500 development images supplies its own Typed Sum plan, predicted stitch partners, vertices and commands from fit 1212. **Free** uses the original vertex decoder. **Geometry** uses the same predicted drawing and a bank of 10,000 training garments. It estimates which combinations of vertex positions vary together on panels with the same cyclic sewing slots, flips and self joins. **Role** also asks for matching operations and donors. The generator uses named panel slots. The local estimator ignores names. It changes only vertex positions. No validation correspondence, target command or target coordinate is available at decoding.

For a generated panel, subtract its centroid and divide by the RMS vertex radius. Align compatible training panels by cyclic shifts and choose the nearest 32, with at most one shift per source panel. Given mean μ, sample covariance C and normalized query x, return

```math
x' = x - 0.05^2 (C + 0.05^2 I)^{-1}(x-μ).
```

This moves low-variance directions more strongly toward the training mean. Average across equivalent query starts, then restore centroid and radius. Use at least eight sources. Of 4,975 panels, 4,818 had a role pool, 114 fell back to Geometry and 43 stayed unchanged. In the pilot the decoder gave the same geometry after renaming panels and shifting boundary origins. Neither new decoder changes the size of the topology vocabulary.

## Before independent projection

Each column concerns the same 500 images. All generated. We recomputed geometric correspondence separately for each decoder. A recovered program requires all predicted instructions to agree with independent targets at 3 mm. Feasibility additionally requires that the model's own inequalities can be met within the 10 mm L1 cap in the linear motion model. This last test omits cutting, rematching and T2.

| Initial decoder | Complete matches | Recovered programs | Feasible programs | Cutting failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Free | 184 | 95 | 76 | 77 | .74219 | .76174 |
| Geometry | 184 | 94 | 85 | 33 | .74665 | .75866 |
| Role | 185 | 94 | 85 | 32 | .74692 | .76134 |

Role gained 12 feasible programs and lost three compared with Free, +1.80 percentage points [0.19, 3.67]. Of the 12 gains, ten had already recovered the intended instructions and two acquired complete matches. Of the losses, one exceeded the movement budget and two lost complete matches. Role also removed 47 cutting failures and introduced two, −9.00 points [−12.16, −6.32]. Holding Free's original correspondence fixed, it corrected 2,364 seam violations and introduced 900. These intervals use 10,000 paired bootstrap draws over the 325 reference contour groups and are conditional on this fit.

The two variants had **exactly the same 85 feasible designs**. Geometry lost .00308 mean F1 against Free, beyond the .002 margin. Role lost .00040 and satisfied the other screening criteria. Only Role advanced. We cannot credit its extra information with the feasibility gain.

On the 111 unseen signed contours the methods had four, six and five complete correspondences and zero, one and one feasible programs. Role lost .00817 in mean stitch F1 on this subset. The nested 42 novel multigraphs had zero complete matches in all arms. Their improved cutting scores cannot resolve missing partners.

## Are the coordinates still close to Free?

The [motion audit](../reports/shapemotion_counts.csv) found a mean within-design vertex L1 change of 7.67 mm for Role. At least one vertex moved over 10 mm on 455 of 500 designs. This is an initial generation intervention. The subsequent 10 mm movement cap is relative to each decoder's own output. There is no shared 10 mm bound relative to Free across both steps.

The median panel maximum was 9.52 mm and the 99th percentile was 65.10 mm. Fifteen panels in 14 designs exceeded 100 mm. The largest change was 509.991 mm on a nine-vertex panel with RMS radius 346.148 mm. It had 163 compatible training panels, yet the nearest normalized RMS distance was 0.611. The scale restoration factor was 0.9996. Little of the displacement came from that final rescaling.

We [integrated signed area](../scripts/audit_shape_area.py) along the actual curves using Green's theorem. The [panel transition counts](../reports/shapemotion_area.csv) separate endpoint polygons from sewn outlines. All 19 endpoint sign reversals retained the sign of the curved boundary, including the largest displacement. A different panel changed curved area sign and failed cutting both times. Signed area alone cannot establish a valid winding for a self-intersecting outline. Of the 4,975 panels, 78 changed from cutting failure to pass and three from pass to failure. In the table, fail_10 denotes a failure before and pass after. A garment can contain several affected panels.
