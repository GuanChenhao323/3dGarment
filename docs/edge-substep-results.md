# A local edge projection survives the remaining updates on five designs

[Decision and method](edge-substep.md) · [Counts](../reports/edge_substep.csv) · [Replay](../experiments/assembly/edge_substep.py)

We repeated the first failing substep on six initially clear source garments. With the body present, 13 intersecting triangle pairs immediately after integration reduced to eight distinct pairs of edges. We corrected all eight, including contacts whose triangles would have separated later without help. Both interventions removed all nine target crossings immediately. One returned after restoration. None returned after projection.

| Condition | Intervention | Target pairs remaining | Other old pairs remaining | New terminal pairs | Clear garments / 6 | Clean improvements / 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| With body | Original | 9 | 5 | 0 | 0 | 0 |
| With body | Restore | 1 | 4 | 0 | 4 | 3 |
| With body | Project | 0 | 4 | 0 | 5 | 5 |
| Without body | Original | 7 | 5 | 0 | 0 | 0 |
| Without body | Restore | 0 | 5 | 0 | 5 | 4 |
| Without body | Project | 0 | 5 | 0 | 5 | 5 |

A clean improvement removes every persistent integration crossing on that design, introduces no new terminal pair, and increases mean seam separation by at most 0.1 mm. It can leave other original intersections. With the body, projection never increased mean separation at the reported precision. Restoration increased it by up to 0.214 mm. The largest pre-rounding displacements over the six garments were 4.003 mm for projection and 4.707 mm for restoration. Without the body, 16 face pairs reduced to nine edge pairs. The largest increase after projection was 0.0015 mm.

All four remaining terminal pairs with the body came from the other onset group in the original run. A designer cannot infer the success of assembly from this single substep. We selected the intervention time from the [original failure trace](assembly-substeps-results.md). The next experiment must detect contacts online and check whether the improvement persists as the seams close. No production setting has changed.

## Replay

Use the environment in [the substep study](assembly-substeps-results.md) and the sealed [first contact archive](crossing-update-results.md). Run `--first` and then no flag for a fresh archive. To verify the published record use

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_edge_substep.py tests/test_edge_substep_reports.py
"${cpu[@]}" -m experiments.assembly.edge_substep "$val" "$addr" "$refs" "$star" --published
```

The [online follow-up](edge-prefix-results.md) tests the same responses from the start of sewing through frame 39.
