# S479. How many contacts would a successful correction have to change?

[Protocol](incident-errors.md) · [Implementation](../experiments/structure/incident_errors.py) · [Aggregate errors](../reports/incident_errors_scores.csv) · [Confusion counts](../reports/incident_errors_confusion.csv)

For each image we take the emitted Height graph and compare its original instructions with the [S478 layout reader](layout-reader-results.md). The graph is fixed. We score designs admitting a consistent signed sewing order, omitting free edges, and report the full denominator alongside them. We first minimize the number of wrong types or donors, then the number of panel pairs involved and then residual amount errors among correct directed instructions. We resolve any remaining ties by traversal and assignment order. Mapping choices can differ between readers. A zero directed or numerical error count reproduced the corresponding whole-design indicator for every image. These mappings use reference answers.

| Cohort | Reader | Correct order | Failed direction | Only one stitch | Only one panel pair | All share a panel | Connected error graph |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Height | 323 | 122 | 26 | 32 | 34 | 42 |
| 500 | Both | 323 | 124 | 28 | 32 | 37 | 42 |
| 111 unfamiliar contours | Height | 32 | 22 | 2 | 4 | 4 | 8 |
| 111 unfamiliar contours | Both | 32 | 23 | 3 | 4 | 4 | 5 |
| 42 unfamiliar graphs | Height | 6 | 6 | 2 | 2 | 2 | 2 |
| 42 unfamiliar graphs | Both | 6 | 6 | 1 | 1 | 1 | 1 |

The last four columns overlap. A failed direction includes the wrong operation. Of 7,369 stitches on the 323 compatible plans, the original predictions had 537 directed errors including 77 wrong donors within the correct type. The layout reader had 638 including 92 wrong donors. The number of additional numerical errors fell from 809 to 678. These are counts on different sets of directionally correct seams.

On the six unfamiliar orders the 41 original errors occurred on 31 panel pairs. They included 16 confusions between ease and gathering, 16 between ease and equality, three between gathering and equality and six opposite donors. The layout reader had 59 errors across 45 pairs. Only four of the 22 direction failures on unfamiliar contours involved one erroneous panel pair. This motivates [testing information from neighboring contacts](incident-reader.md). A disconnected set of errors could still reflect one shared cause. The counts do not show that any particular input can resolve it.

## Reproduction

Use the [S478 environment](layout-reader-results.md#reproduction) and private archives. The same cohort and correspondence checks run for the pilot of eight and all 500 with verification at each stage.

```bash
run_stage experiments.structure.incident_errors "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_errors.py tests/test_incident_error_tables.py
```

Protocol b6fa83b8, scoring 9cb4f997, aggregate checks f38c7d34. Full receipt `5ce344187ec3e864d2638021b65c8cee33f5db5b23dc8223e039a1fecf382e83`.
