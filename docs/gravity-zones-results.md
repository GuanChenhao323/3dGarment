# S310. Tight seams can coincide with a fallen garment

[Protocol](gravity-zones.md) · [Counts](../reports/gravity_zones.csv) · [Paired transitions](../reports/gravity_pairs.csv) · [Changes](../reports/gravity_changes.csv)

Use all seven [generated pairs](generated-zones-results.md). Two pairs started with self-intersections and failed in both arms. The remaining ten corrected trajectories matched every proposal and frame hash in the 40-frame pilot prefix and finished 240 frames. None required a whole-step fallback. All 24,000 inspected corrected endpoints were clear by the nonlocal test. We cannot exclude crossings between samples. Original runs had a comparable check at the final frame only.

| Commands | Update | Clear at end | Fell | Retained, converged and clear | Also within all deterioration limits | Also peak gap ≤3 mm |
|---|---|---:|---:|---:|---:|---:|
| Emitted | Original | 2 | 4 | 0 | 0 | 0 |
| Emitted | Rigid | 5 | 3 | 2 | 1 | 0 |
| Procedure | Original | 2 | 4 | 0 | 0 | 0 |
| Procedure | Rigid | 5 | 3 | 2 | 1 | 0 |

Each column uses seven designs per row. Each arm gained three clear endpoints and one retained opening with no reverse transitions. Grouping by which version passed the independent 2D check gave the same primary, quality and closure totals. The correction acted on 4,923 later steps for Emitted and 3,111 for Procedure in addition to 778 and 613 in the first 40 frames. The change table stores sums for before and after and the median of individual differences. Divide by scale to obtain mm or unitless strain.

## Where closure failed

A [post hoc intersection of the pass sets](../experiments/assembly/gravity_closure.py) found that both commands retained the same two designs. One exceeded both the mean-gap and strain deterioration limits under both commands. The other met all three relative limits. Peak gaps across the retained designs ranged from 3.568 to 10.156 mm for Emitted and 3.303 to 9.605 mm for Procedure. All five corrected trajectories that met the 3 mm limit in isolation had fallen. The same held for all eight qualifying original trajectories. These are paired versions of seven selected designs, with no independent replication implied.

Neither arm reached two joint successes. Keep the original production solver. Further diagnostics would need to separate opening support from seam closure on retained cloth. This study can neither rank the command sources nor validate wearable fit.

## Reproduction

Use the [S309 environment and archives](generated-zones-results.md#reproduction). The first four commands create new receipts on fresh outputs. On existing outputs run only the remaining checks. Replay verifies stored trajectory digests and endpoint measurements without repeating integration.

```bash
sim=(experiments.assembly.gravity_zones "$val" "$addr" "$refs" "$star")
audit=(experiments.assembly.check_gravity_zones "$star")
"${cpu[@]}" -m "${sim[@]}" --first
"${cpu[@]}" -m "${audit[@]}" --first
"${cpu[@]}" -m "${sim[@]}"
"${cpu[@]}" -m "${audit[@]}"
"${cpu[@]}" -m "${sim[@]}" --published
"${cpu[@]}" -m "${audit[@]}" --published
"${cpu[@]}" -m experiments.assembly.gravity_closure "$star"
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_*gravity_zones.py tests/test_gravity_zone_tables.py
```

Pilot `70de268f38ffa34ca2a8988db9e867181c05a8b9adfa9bc493c99a7687355167`. Full `8d3b102f2233797d4a25abe2ada3c84a5fe44fd2ac35af0712ddecd4df5e52ff`. Audit `e1efc5c430472d07083ed1cd830616ce99244b3e724369da3d7fa0d5af967905`.
