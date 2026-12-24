# Chord length helps matching, but vertices and curves need to agree

[Protocol](boundary-swaps.md) · [Counts](../reports/boundary_swaps.csv) · [Paired changes](../reports/boundary_swaps_pairs.csv) · [Implementation](../experiments/structure/boundary_swaps.py)

The image-only planner recovered the exact discrete contour on 177 of 500 designs. On 59 of those 177, geometric matching still missed at least one seam. We held the generated edges, stitch graph, flips and discrete order fixed. To supply geometric information, we chose a single legal alignment minimizing squared differences between centered vertices. For evaluation, the ordinary matcher independently reassigned panels and edges on every resulting drawing.

![Signed recovery and pre-solve geometry checks on two overlapping populations](../paper/boundary_swaps.svg)

The lighter extent measures complete signed matches. Dark fill counts those also passing T1 and every independent length within 3 mm. The two labels give these counts in order. Reference-assisted substitutions take place before solving. They can greatly exceed the displacement budget of the solver. The two populations share four designs. The right panel supplies target degree counts in addition to the image.

| Substitution | Signed among 59 misses | Signed among all 177 | All checks among 177 | Signed among nine exact profile plans |
|---|---:|---:|---:|---:|
| None | 0 | 118 | 74 | 0 |
| Panel size | 14 | 124 | 8 | 1 |
| Rotation | 3 | 114 | 70 | 0 |
| Size and rotation | 16 | 126 | 8 | 1 |
| Chord length | 20 | 127 | 14 | 1 |
| Chord direction | 8 | 110 | 17 | 0 |
| Curve shape | 4 | 117 | 58 | 0 |
| Vertices | 47 | 161 | 78 | 5 |
| Vertices and curves | 59 | 177 | 125 | 9 |

Among the 59 misses, length substitution recovered 14 signed matches that direction substitution missed, losing two in return. The difference was just one against zero on the nine profile examples, and one against zero on the four new image-only exact plans. Correcting panel size and rotation recovered 16 of 59. Vertex replacement recovered 34 cases missed by that combination while losing three in return. This points to local vertex prediction as a stronger lead than correcting a global frame. It gives little evidence that the length effect generalizes to unseen panel graphs.

Each length or direction substitution reclosed the loop by subtracting its mean chord vector. A length change can therefore turn edges and vice versa. The full vertex swap preserves each predicted curve in its chord frame. Three of 177 conversions failed for each of Direction, Vertices and Shape. All remain in the denominators. Pair F1 counts invalid results as zero. Chamfer means use valid drawings only.

Better assignment can coincide with worse sewing geometry. Across the 177 exact plans, replacing chord lengths raised mean stitch F1 from .8818 to .9284 but lost 61 initial passes of cutting and independent lengths and gained one. Independent scaling of stitched panels can break previously satisfied relations. Even a vertex swap produced 26 gains and 22 losses. None of the partial substitutions passed both checks with a signed match on any of the nine profile examples. The full replacement matched all nine.

Use [same-budget supervision](chord-frame.md) to test whether a trainable post-closure residual can improve both assignment and verification. The component swaps cannot be used to generate designs at inference.

## Reproduction

Run `python -B experiments/structure/boundary_swaps.py "$star" "$paired" "$refs"` with the private archived S123 root and frozen paired development inputs. The first eight and all 500 ledger entries are checked separately. Use `--published` to recompute and compare against the archived records and public tables. Run `python -B -m paper.plot_boundary_swaps` from the repository root for the figure.

Code cfa11fbc. First 83cb7a2d708c8a4c962af7b8ccd550080d3532560957f996a81a38a16ffdc29f. Full 616dcc81b9514f36f3e7eb7eb27a63ca6f9406c33a4f64ca41b237b4fdea3c5f.
