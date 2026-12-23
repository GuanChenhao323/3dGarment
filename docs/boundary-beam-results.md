# S79. More feasible boundaries, little change in the selected garment

[Protocol](boundary-beam.md) · [Counts](../reports/boundary_beam.csv) · [Paired differences](../reports/boundary_beam_pairs.csv) · [Decision](../reports/boundary_beam_gate.csv)

The 500 images received the same total allowance of 12,592 local panel states in each condition. Whole takes these from complete image-generated proposals. Raw and Balanced allocate places to distinct cyclic boundaries. Balanced first redistributes scores between corresponding seam endpoints without changing any feasible garment's score. The final search, operation readout and evaluation are common. Each method uses the image-generated anchor and inherits the cost of S71.

| Allocation | Retained states | Supported contours | In first four | First contour | First direction | First amount |
|---|---:|---:|---:|---:|---:|---:|
| Whole | 12,592 | 241 | 211 | 185 | 134 | 75 |
| Raw | 8,160 | 266 | 228 | 187 | 138 | 75 |
| Balanced | 10,887 | 319 | 234 | 187 | 138 | 75 |

The support column allows a reference-informed search over the retained panels. Exact contours check the whole cyclic layout including free edges. Direction and amount also require the correct seam operation and donor, then the reference amount tolerance. These are discrete program tests before drawing or simulation. There were no empty outputs, search caps or unresolved witness queries. The 132 short Raw lists and 32 short Balanced lists remain in the denominator.

Compared with Whole, Balanced added 91 supported designs and lost 13. The paired difference was +15.6 percentage points with a 95% group bootstrap interval of +11.16 to +20.46. The first four gained 35 and lost 12, giving +4.6 points (+1.62 to +7.58). The first output gained four and lost two exact contours, giving +0.4 points (−0.57 to +1.36). Numerical program hits stayed identical on every design. These intervals describe repeated development comparisons across 325 groups. There is no confirmatory test here.

On 42 unfamiliar graphs, Whole, Raw and Balanced supported seven, four and eight exact contours. The first predictions each recovered one exact contour and zero numerical programs. Balanced lost 426 of 2,128 panel options to unsupported contacts, leaving 1,702. The preset ten-target condition failed. We next test whether reserving both sides of a contact can use that space.

## Relation to recent work

[SewFusion](https://arxiv.org/html/2609.23548v1) conditions continuous geometry on discrete topology and exposes the geometry model to predicted topology. Our measurements isolate an earlier loss, when a required cyclic boundary is unavailable to the drawing stage. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/html/2607.21213v1) infers connectivity and correspondence from supplied panel geometry. Here we must generate the panel boundaries themselves. These input differences preclude a direct performance comparison.

## Reproduction

Use the [S74 environment and inputs](port-neighborhood-results.md#reproduction) and [S78 grading archive](shadow-contour-support-results.md#reproduction). To generate a fresh prediction set omit `--published` from the first line. Grade with `--first` and then with no flag. The following commands replay sealed runs.

```bash
"${cpu[@]}" "$s/boundary_beam.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_boundary_beam.py" "$ft" "$star" "$paired" "$refs" --published
```
