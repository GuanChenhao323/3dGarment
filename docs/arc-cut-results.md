# S283. Arc motion adds no complete cut pass

[Protocol](arc-cut.md) · [Scores](../reports/arc_cut_scores.csv) · [Paired changes](../reports/arc_cut_pairs.csv) · [Search](../reports/arc_cut_search.csv)

We restored every Sewn change in [S282](continuous-cut-results.md) before attempting any arc movement. On the autonomous drawings, ten designs contained 17 remaining panels whose vertices were all pinned. Nine designs had only these panels left to fix. Neither arc variant cleared a single panel in this condition. In the supplied condition eight designs had 16 pinned panels. Seven had no other failures. Rigid repaired one panel with an upper bound of 7.769 mm on displacement rounded to the nearest micrometre. That design had another defect. Flexible retained the change and added none. No additional unsewn length changed at the reported precision.

| Plan | Search | Accepted including retained | Optimizer failed | No guard | Failed final cut | Failed designs / 42 |
|---|---|---:|---:|---:|---:|---:|
| Autonomous | Rigid | 0 | 15 | 1 | 1 | 24 |
| Autonomous | Flexible | 0 | 13 | 1 | 3 | 24 |
| Supplied | Rigid | 1 | 14 | 0 | 1 | 22 |
| Supplied | Flexible | 1 | 14 | 0 | 1 | 22 |

The optimizer clipped some trial steps to its numerical bounds. We reconstructed and checked final candidates separately. Protected lengths held to 0.000001 mm on the one accepted change. Failure categories describe the last attempt for each panel. Local failures cannot rule out other solutions. The original autonomous failure count was 25 and the combined decrease is only one, below the threshold of three. Neither variant advances. The 42 autonomous designs still have zero joint successes. These arc searches preserve the generated plan, including incorrect pairings.

## Movement check

For a circular arc of length L and signed half-sweep u, the norm of the second derivative with respect to normalized arc length is 2|u|L. A line contributes zero. On each of N = 256 equal intervals, the deviation of the vector difference between the two curves from its linear interpolant is bounded in Euclidean norm by the sum of their second derivative bounds divided by 8N². Thus we add √2 (|u₀|L₀ + |u₁|L₁)/(4N²) to the maximum sampled L1 distance for each corresponding edge pair. Take the maximum over edges. This floating-point check covers the interiors as well as the vertices. It uses the original raw drawing as origin even though the objective measures deviation from the solved drawing.

## Replay

Use the [S282 environment and archive](continuous-cut-results.md#replay). The [arc solver](../experiments/structure/arc_cut.py) and [evaluation](../experiments/structure/grade_arc_cut.py) are present at `1b27967a`. The arc columns report additional repairs only. The score columns include restored S282 changes. The pilot includes the first eight ranks. Full aggregate tables always use the same 42 unfamiliar graphs per arm.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_arc_cut.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_arc_cut "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_arc_cut "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_arc_cut "$star" "$paired" "$refs" --full
sha256sum "$star/arc_cut"/{first,all}/done.json
```

Pilot receipt `8ae9f4d0276794c93006ae0256503514c01107d1aa6c56d3042f3f8faf24a831`. Full receipt `8b02fa47bbb002a3c5e207b39e28fd32c7b24958570968ed2d7c04576145c19f`.
