# S102. Free-edge subdivision changes complete correspondence

[Protocol](free-competition.md) · [Match changes](../reports/free_competition.csv) · [Obstacles](../reports/free_obstacles.csv) · [Matcher](../experiments/structure/sewn_mapping.py) · [Runner](../experiments/structure/free_competition.py)

We kept every 8B prediction fixed. Splitting each unsewn generated edge at its parameter midpoint changed complete correspondence on 20 Geometry inputs and 15 Program inputs. No stitch, continuous curve, instruction or panel assignment changed. This sensitivity comes from representing and sampling curves as separate entries in the edge cost matrix. The result concerns this assignment procedure. [Implicit-field pattern reconstruction](https://arxiv.org/html/2601.17740v1) also reports panel overlap, edge counts and stitch F1. We do not assume it uses our matcher.

![How a free interval can take the target seam’s match](../paper/free_competition.svg)

In the synthetic illustration all three rows lie along the same straight boundary. With 16 uniform samples per segment, the 80–100 mm sewn edge costs 6.28 mm against the reference sewn edge. After subdivision, the unsewn 40–80 mm segment costs 2.85 mm. The minimum-cost assignment gives the reference seam to this unsewn segment. The [figure test](../tests/test_sewn_verification_reports.py) checks both full assignments by enumeration. The drawing illustrates the mechanism independently of the measured counts.

## Complete matches on 500 images

The original number of recovered stitches and complete matches reproduced on every input, including 26 and 32 rejected generations. For each intervention the number of complete matches also equalled the number preserving signed cyclic order. Changes below are relative to the original assignment for that generator.

| Free-edge treatment | Geometry complete | Gained / lost | Program complete | Gained / lost |
|---|---:|---:|---:|---:|
| Original | 141 | 0 / 0 | 126 | 0 / 0 |
| Split generated | 123 | 1 / 19 | 119 | 4 / 11 |
| Split reference | 121 | 2 / 22 | 113 | 1 / 14 |
| Split both | 137 | 1 / 5 | 125 | 1 / 2 |
| Only match sewn edges | 152 | 11 / 0 | 139 | 13 / 0 |

The last row gives the matcher knowledge of which target edges are sewn. It uses neither the right pairs nor the target operations to select edges. Removing competition for unsewn positions can also force geometrically implausible matches. In fact total matched seams fell from 7,823 to 7,821 for Geometry and from 7,632 to 7,607 for Program. Matched seam counts changed on 144 and 141 inputs respectively. None of the five treatments produced any complete match among the 111 unfamiliar contours.

## Which part of a match fails?

Among the [12 incomplete losing drawings with the right signed order](verification-paths-results.md), three of six Geometry drawings and all six Program drawings recovered signed correspondence with the sewn-only matcher. On two others no consistent cyclic alignment existed under the original panel assignment. On the last, maintaining cyclic order and orientation would have raised the total sewn-edge cost by more than 2 mm. This comparison triggered [post-solve verification](sewn-verification-results.md).

The broader population differs. Among **all** incomplete drawings with the right signed order, the frozen panel matching precluded an ordered correspondence on 34 of 48 Geometry and 40 of 56 Program drawings. For each generator, three further cases needed a costlier assignment of sewn edges, with no cases recoverable solely by a tie. A strategy that only changes how unsewn edges are represented leaves the larger panel problem open.

For a fixed panel map, choose one sewn edge per connected component. Any valid map must send it to one of the sewn edges on the assigned panel. Its image determines all successors along that panel and the partner across each stitch, recursively determining the component. We reject inconsistent assignments and retain the least expensive valid rotation in each component. Independent component minima sum to the global minimum because the fixed panel map gives distinct components disjoint destinations. Only this diagnostic uses the true partnerships and orientation. The ordinary sewn-only matcher does not.

## Reproduction

Use the [8B development paths](verification-paths-results.md#reproduction), including the sealed contact analysis. Run without `--published` on a fresh tree. The private records store per-case correspondences, optimal signed assignments and costs. The first eight records are recomputed and checked during the full run.

```bash
taskset -c 27 "$py" -B "$s/free_competition.py" "$star" "$Continuation" "$Large/paired" "$Refs" "$Validation" --published
```
