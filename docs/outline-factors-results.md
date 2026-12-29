# S277. Correct dimensions still leave most panel assignments incomplete

[Protocol](outline-factors.md) · [Code](../experiments/structure/outline_factors.py) · [All comparisons](../reports/outline_factors.csv)

Replacing the width and height of all 828 panel outlines nearly halved the mean distance to the intended panel, from 18.06 to 9.56 mm. It recovered complete correspondence for only two additional designs. The normalized reference shape recovered six and lost one even though the distance remained higher at 14.79 mm. This distinction motivates a correction to the shape within a panel.

The original images generated coordinates on the supplied plans with true commands in [S274](novel-realization-results.md). These replacements affect only the first assignment of panels. The edge matcher still sees the actual generated drawing. No intervention changes any valid drawing or earns a joint pass. The last column is a subset selected after observing failures in S274. It contains only designs with every intended seam and cutting already passing after solving.

| Source of replacement | Mean intended distance (mm) | Matched seams / 2,194 | Complete / 42 | Gains / losses | Complete / 14 |
|---|---:|---:|---:|---:|---:|
| None | 18.056 | 1,652 | 5 | 0 / 0 | 0 |
| Size | 15.819 | 1,611 | 6 | 4 / 3 | 2 |
| Aspect | 16.126 | 1,649 | 5 | 2 / 2 | 2 |
| Size and aspect | 9.559 | 1,713 | 7 | 2 / 0 | 1 |
| Normalized shape | 14.785 | 1,737 | 10 | 6 / 1 | 4 |
| Size and normalized shape | 11.165 | 1,848 | 15 | 10 / 0 | 5 |
| Aspect and normalized shape | 12.053 | 1,721 | 7 | 4 / 2 | 2 |
| All three | 0 | 2,169 | 33 | 28 / 0 | 14 |
| One reference scale for the garment | 18.220 | 1,663 | 10 | 6 / 1 | 4 |
| Free model width and height | 19.325 | 1,535 | 6 | 3 / 2 | 1 |

These effects interact. Replacing both dimensions raises complete matching by two on predicted shapes and by 23 on normalized reference shapes. A single multiplier computed from the targets also reaches 10 completions while increasing mean distance. This cautions against choosing a model on assignment alone. Using the earlier Free widths and heights instead loses 117 stitch hits. Only that last substitution avoids additional target geometry, and it still assumes the supplied plan.

**Decision.** The normalized outline wins the planned comparison with both dimensions. Test [a panel-conditioned correction](panel-feedback.md). Keep cutting, independent grade and fidelity active. A saturated target contour leaves nine incomplete designs because edge geometry remains predicted.

## Replay

Use the [S274 environment](novel-realization-replay.md) and its completed drawing and assignment archives. At `22765443` run

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.outline_factors "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.outline_factors "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.outline_factors "$star" "$paired" "$refs" --full
sha256sum "$star/outline_factors"/{first,all}/done.json
```

First receipt `5cacd96d55917037904180bc6b387c6f420c3b7be287756f974c02f58d39376c`. Full receipt `f8f776dd10fc1cbd4d464758aff666f0dde2ee7f2103e0cdc9f7536aed018dc0`.
