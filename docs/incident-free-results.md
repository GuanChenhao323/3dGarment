# S482. Anonymous instructions on the original free-form drawings

[Protocol](incident-free.md) · [Prediction](../experiments/structure/incident_free.py) · [Evaluation](../experiments/structure/grade_incident_free.py) · [Scores](../reports/incident_free_scores.csv) · [Paired changes](../reports/incident_free_pairs.csv) · [Projection decision](../reports/incident_free_gate.csv)

Both frozen 8B adapters generated curves and stitch partners from the same 500 images. Their training manifests agree on the program file and the two validation geometry files have the same digest. We retained 26 Geometry and 32 Program rejections, plus 10 and 11 cases with no match. Each source kept its own assignment from raw predicted geometry throughout. The two anonymous readers received the generated graph alone and used their learned amount grids. Procedure uses named addresses, Rooted is the earlier anonymous comparison and Emitted uses the Program adapter's own commands.

| Reader | Geometry directed stitches | Geometry full directions | Geometry full rules | Program directed stitches | Program full directions | Program full rules |
|---|---:|---:|---:|---:|---:|---:|
| Procedure | 7,096 | 97 | 70 | 6,968 | 83 | 64 |
| Rooted | 6,854 | 86 | 71 | 6,739 | 77 | 67 |
| Pair | 6,809 | 71 | 61 | 6,716 | 63 | 55 |
| Incident | 6,847 | 78 | 65 | 6,744 | 68 | 58 |
| Emitted | — | — | — | 7,006 | 96 | 67 |

There were 14,266 target stitches per source. Complete geometric correspondence held in 141 and 126 designs, including zero of the 111 unfamiliar contours and hence zero of the 42 nested unfamiliar graphs. These failures precede command selection. They preclude a comparison of complete rule recovery on those subsets under this assignment.

The preselected Pair reader fell nine complete programs short of Procedure on each source. Even if every complete program survived projection, 61 and 55 could not reach the previously measured Procedure Joint counts of 63 and 58. Neither source passed the screen. No additional projection was run. These are command checks on archived drawings. They cannot establish a new effect of training the generator with relations.

## Reproduction

Use the [single-thread environment](layout-reader-results.md#reproduction), the [8B validation and address paths](discordant-assembly-results.md#reproduction) and [both refits](incident-reader-results.md#reproduction). Run the first eight, replay, then all 500 and replay. Keep the archives on the research server.

```bash
DRAW=f62ed778991cfe41876d460d7d19188204d94b7bc6fd7ec895b23b3ff53cf682
run_stage experiments.structure.incident_free "$ROOT" "$PAIRED" "$val" "$addr"
run_stage experiments.structure.grade_incident_free "$ROOT" "$val" "$addr" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_free*.py
```

Protocol 74ade0c0, prediction bab0349f, evaluation 65f09c23, checked aggregates 3d926e19. Full evaluation receipt `4b11004440b3caef9d3fdd10cff0609ae952772ff2181e3f38c54b5c05828dd4`.
