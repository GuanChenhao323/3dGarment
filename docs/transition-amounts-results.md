# S460. Numerical coverage of generated sewing programs

The [registered test](transition-amounts.md) asks whether compressing training examples to a median removes valid programs. We reused the [S459 layouts and label menus](transition-vocabulary-results.md). A reference can select one plan per design, one consistent correspondence and one intact numerical vector per bundle. All seams must agree on operation, direction and amount within 3 mm at the reference receiving length. Sewn compares cyclic sewing order with flips. Exact also checks positions of free edges. Both count failures in the denominator.

## What the reference can recover

The training vocabulary has 3,207 address-specific labels. Compact keeps up to 15 vectors per label (13,933 total). Local uses observations and medians (42,616 total). Path permits interpolation between lexicographic neighbors in decoded ratio space, sharing one coefficient across a vector. Shared pools intact vectors across addresses with the same ordered typed code, preserving the distinction between fixed and variable gathers. The available labels at each address stay fixed.

| Candidates | Labels | Check | Designs | Median | Compact | Local | Path | Shared | Either | Directions correct |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | Predicted | Sewn | 500 | 119 | 149 | 191 | 199 | 201 | 201 | 201 |
| Height | Any offered | Sewn | 500 | 131 | 191 | 279 | 300 | 309 | 309 | 309 |
| Whole | Predicted | Sewn | 500 | 125 | 158 | 204 | 213 | 215 | 215 | 215 |
| Whole | Any offered | Sewn | 500 | 141 | 209 | 308 | 331 | 343 | 343 | 343 |
| Whole | Any offered | Exact | 500 | 91 | 130 | 188 | 201 | 211 | 211 | 211 |
| Whole | Predicted | Sewn | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Whole | Any offered | Sewn | 42 | 1 | 1 | 4 | 6 | 7 | 7 | 7 |
| Whole | Any offered | Exact | 42 | 0 | 0 | 1 | 2 | 3 | 3 | 3 |

Height keeps the original layout. Whole includes Height and up to three S455 alternatives. Either allows Path or Shared at each bundle. The 42 unfamiliar graphs are a subset from the same procedural source. The last column omits the amount test. All median outcomes were checked against S459. The [scores](../reports/transition_amount_scores.csv) include the training mode, the 44 additional graph matches and the overlapping subsets.

Among the 167 additional Whole successes with Local versus medians, 78 were reachable with predicted labels and 89 required relabeling. [All three additional successes on the 42](../reports/transition_amount_pairs.csv) required relabeling. Beyond Local, Path and Shared both covered two additional designs in that subset and Shared alone covered one more. With free edges included, Local gained one and Shared added two more.

## Decision

Changing only the amounts of the emitted labels cannot recover a full program on the 42. Both thresholds for testing broader numerical support with label selection were met. Shared covered every feasible directed match in this sample. These counts require reference access. [S461](bundle-success-results.md) tests whether a reader can actually choose these values on a single predicted layout. No contour accuracy, physical assembly or generalization outside the source library follows from these bounds.

## Reproduction

Use the [S450 environment, inputs and run_stage](repeated-presence-results.md#reproduction), with the S459 archive and the same regional training vocabulary. The first eight and the 500 were each replayed.

```bash
run_stage experiments.structure.transition_amounts "$ROOT" "$PAIRED" "$REFS" "$DATA"
python -B -m pytest -q -p no:cacheprovider tests/test_transition_amounts.py tests/test_transition_amount_tables.py
```

Protocol c90a87e3, implementation 5bb3ba42, checked tables d8a1964f. Full receipt `6390c3abd2013f9e6fefd6e7594207a220ceea07fbea562173a4abbd421a830d`.
