# S458. Recovering the graph still leaves the instructions unresolved

[Protocol](transition-instructions.md) · [Implementation](../experiments/structure/transition_instructions.py) · [Counts](../reports/transition_instruction_counts.csv) · [Paired availability](../reports/transition_instruction_pairs.csv)

Among the 42 unfamiliar graphs, **none** of the six additional graph matches supplied a full set of predicted operation types. Only three of the six even admitted the correct order and orientation of sewn edges. This limits the effect of any decision rule on this list, including a decision rule with access to the reference.

![Which requirements survive on designs with a new graph match](../paper/transition_instructions.svg)

## One correspondence across all seams

The [Whole proposals](count-transitions-results.md) and the original Height plan remain unchanged. For each plan, an admissible map takes each panel cycle to one target cycle, preserves successors and mates, and respects the flip of each stitch. The sewn test discards free positions before mapping. The exact test keeps them. Both allow panel renaming and cyclic rotation. Neither compares arc lengths of the generated contours.

For a given reader, maximize the weakest agreement across all seams under one such map, using the [existing matching routine](../scripts/audit_ordered_instructions.py). Higher levels require every preceding condition. An operation type is equality, ease or gather. Directed operations additionally require the correct donor. The final level allows at most 3 mm discrepancy after applying the parameter to the reference receiver, checking the boundary of the allowable interval for ease. Different readers and metrics can use different proposals. All structural matches were rechecked against S455.

| Predicted operations, sewn positions | Graph | Order and flips | Types | Directed sides | Within 3 mm |
|---|---:|---:|---:|---:|---:|
| Height, 500 | 331 | 323 | 211 | 201 | 119 |
| Height plus Whole, 500 | 375 | 359 | 226 | 215 | 125 |
| Additional graph hits, 44 | 44 | 36 | 15 | 14 | 6 |
| Additional hits on unfamiliar contours, 13 | 13 | 9 | 2 | 2 | 0 |
| Additional hits on unfamiliar graphs, 6 | 6 | 3 | 0 | 0 | 0 |
| Additional hits on common count misses, 4 | 4 | 2 | 0 | 0 | 0 |

Rows overlap. Of the 44 new graphs, eight failed order or flip, 21 first failed operation type, one first failed direction and eight first failed the numerical tolerance. Six passed all checks. Including free edges reduced the six to five. On the 44 at sewn resolution, the training mode passed on four designs, all also covered by the predicted commands. Universal equality covered three. On the full 500, the candidate pool had 113 full programs available under both prediction and mode, 12 unique to prediction and one unique to mode.

## Decision

Do not use graph coverage alone as evidence of executable instruction recovery. On the 42, even the full pool with reference selection contains only nine signed orders and zero fully correct predicted type sets. Training mode permits three complete type and direction sets there but none passes the amount check. A next test should separate a missing operation in the bundle vocabulary from a wrong choice among supported operations on the same signed layout. These are limits of a frozen list with its emitted commands. They are not limits of a generator allowed to change its instructions.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction) with the [S455 plans and grades](count-transitions-results.md#reproduction).

```bash
run_stage experiments.structure.transition_instructions "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_transition_instruction_tables.py
python -B paper/plot_transition_instructions.py
```

Study b276cc8b, implementation 865e54a4, tables a50ee959. Pilot receipt `b064e95b280078027b1e30f5a6649fd7ed446fe3ec1deece9b2886071136da9b`. Complete receipt `a4c8ab990bd7f7a050d771bc32167ddae4a20b16bcd832e3a1dd291baa3ce75c`. Both replayed on the research server.
