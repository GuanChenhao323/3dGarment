# How much of a panel mismatch survives sparse sampling?

[Plan](contour-proxy.md) · [Counts by original result and support](../reports/contour_proxy_scores.csv) · [Assignment code](../scripts/check_contour_proxy.py)

The original Joint and Free drawings have 316 matching panel multigraphs out of 500. For each eligible image we measured how much more an incidence-preserving panel correspondence costs than the unconstrained geometric minimum. The columns distinguish original failures at the panel stage, original complete matches, edge-level failures and one tie. An alarm means that the proxy has strictly positive panel excess. The signs of all dense excesses and the previously archived costs were reproduced. The other 184 designs have no feasible incidence mapping and remain in the CSV with zero evaluations.

| Descriptor and cost | Detected / 103 | False alarms / 184 | Flagged among 28 edge cases | Flagged on the tie |
|---|---:|---:|---:|---:|
| Vertex supports | 70 | 18 | 4 | 0 |
| Curved supports | 77 | 14 | 5 | 0 |
| Chord64 | 82 | 20 | 4 | 0 |
| Hull64 | 83 | 20 | 5 | 0 |
| Curve64 | 89 | 10 | 3 | 0 |
| Curve128 | 97 | 3 | 1 | 1 |
| Original dense | 103 | 0 | 0 | 0 |

Curve64 flags 27 cases missed by Vertex and misses eight flagged by Vertex. It removes 15 of the false alarms and introduces seven. The sum of sensitivity and specificity increases by .228. The comparison to Chord64 adds eleven detections and loses four, while removing twelve false alarms and introducing two. Compared with Hull64 it adds eleven and loses five detections. Convexification changes the centroid and spacing, so the full difference cannot be attributed to concavity. Curve64 detects 24 of 26 original panel conflicts on unseen contours with one false alarm among ten complete designs.

Both curve resolutions meet the gate. We take **64 points** forward under the predeclared cost rule. The result establishes that a sparse approximation can reproduce much of the dense matcher's behavior. A training experiment must still demonstrate better image-conditioned predictions without any access to reference assignments at inference.

## Avoiding factorial enumeration

The first implementation stopped at development rank 106, a complete design with more than 20,000 feasible assignments. We retained the run and restarted under a separate directory. In the [exact reduction](../scripts/factor_panel_matches.py), two panels can exchange identities if their loop counts agree and they have the same multiplicity to every third panel. Such exchanges generate all permutations within each class. Any graph isomorphism sends these classes to classes of matching size, loop count and internal multiplicity. Edges between classes all have the same multiplicity for any given pair of classes.

We enumerate isomorphisms of the resulting weighted graphs and solve the minimum-cost bijection independently within each matched pair of classes. Each reduced map represents the product of the class factorials in original maps. We checked both the number and the minimum cost against exhaustive solutions for small graphs, including loops and parallel edges. For a 12-leaf star the single reduced map covers 479,001,600 assignments. The full run checks all archived permutation counts on the disputed cases.

## Relation to prior work

[Cao et al.](https://arxiv.org/abs/2601.17740) encode boundary and endpoint geometry with distance fields. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) infers panel connections and fine correspondences given panel geometry. [SewFusion](https://arxiv.org/abs/2609.23548) models discrete topology autoregressively and panel geometry by flow matching. Here the generated stitch incidences stay fixed. We ask whether a geometry loss can recognize when those incidences disagree with the assignment preferred by the outlines. This diagnostic uses reference panels and gives no head-to-head generation result against those systems.

## Reproduction

Use the [private plan root](check-plan-evidence.md) with the [panel audit](panel-swap-results.md) sealed. Use the same single-thread CPU environment.

```bash
PYTHONPATH="scripts:." "$py" -B -m pytest -q -p no:cacheprovider tests/test_factor_panel_matches.py tests/test_contour_proxy.py tests/test_contour_proxy_tables.py
nice -n18 "$py" -B scripts/check_contour_proxy.py "$paired" "$refs" "$root" --first
nice -n18 "$py" -B scripts/check_contour_proxy.py "$paired" "$refs" "$root"
cmp "$root/contour_proxy_v2/all/scores.csv" reports/contour_proxy_scores.csv
```
