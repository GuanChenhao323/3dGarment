# S461. Selecting seam instructions from the image

The [registered reader](bundle-success.md) keeps the original Height layout on all 500 inputs. The corresponding [S460 reference-assisted bound](transition-amounts-results.md) is 309 with label and amount choice and 201 with only amount choice. The larger Whole pool is unavailable here.

## Choice and independent scoring

The 3,207 address-specific labels in 10,000 training designs reduce to 41 distinct ordered typed codes. For each legal code, Shared multiplies its original conditional softmax probability by the estimated chance of matching every amount in the bundle. Up to 32 nearest training designs carrying that code vote with descending integer weights. Repeated occurrences split each design's weight. A vector earns a vote only if all entries pass within 3 mm using that occurrence's training receiver lengths. Ties favor the local median by distance, then stable order. The query uses no reference lengths or grades.

Locked keeps the predicted label. Local restricts votes and candidates to the current address. Shift rolls the numerical query by 250 places while preserving layout and label probabilities. We sealed the predictions before grading. Each entry below counts complete designs. Types, directions and amounts must agree under one common sewing order. Exact additionally preserves free-edge positions. Named checks the specified locations separately.

| Policy | Types | With directions | With amounts | Exact | Named |
|---|---:|---:|---:|---:|---:|
| Height | 211 | 201 | 119 | 78 | 77 |
| Locked | 211 | 201 | 118 | 78 | 77 |
| Local | 214 | 199 | 120 | 80 | 79 |
| Shared | 214 | 198 | 119 | 79 | 78 |
| Shift | 213 | 197 | 113 | 75 | 74 |

Shared changed 351 of 8,197 bundle labels. It edited 2,906 instructions across 361 designs, including 422 changes of operation or direction across 156 designs. The [score table](../reports/bundle_success_scores.csv) also gives stitch counts and subgroup denominators.

| Shared against | Gained | Lost | Net change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Height | 7 | 7 | 0.0 | [−1.30, 1.43] |
| Locked | 2 | 1 | +0.2 | [−0.43, 0.93] |
| Local | 5 | 6 | −0.2 | [−1.47, 1.08] |
| Shift | 10 | 4 | +1.2 | [0.00, 2.43] |

The [paired estimates](../reports/bundle_success_pairs.csv) resample 325 contour groups for the complete sewn program. Compared with Height, Shared gained 14 complete type sets and lost 11. With directions required it gained seven and lost ten. Only two of the seven new directed matches passed all amounts. Among 191 designs with a directed match under both policies, five gained a complete program and seven lost one. Thus [every complete loss](../reports/bundle_success_paths.csv) still had a directed match, potentially under a different correspondence. The exact and named checks each gained four and lost three.

## Decision

All five policies passed five of 111 unfamiliar contours. None recovered every operation type on any of the 42 unfamiliar graphs. These subsets overlap. Shared missed the [registered gate](../reports/bundle_success_gate.csv) of five net additional programs and did not beat Local. Keep Height and stop before drawing. The difference from Shift alone cannot establish a benefit over the existing reader. This experiment tests an instruction policy on frozen layouts. It does not establish whether the image uniquely identifies seam amounts or whether solving improves pattern geometry.

## Reproduction

Use the [S450 environment, inputs and run_stage](repeated-presence-results.md#reproduction) on the research server. Both prediction and grading passed the eight-design replay and full replay.

```bash
DRAW=aeb8923e5aaaaf283f2d45e2efe40a960d70d60d2058998378a6c3ffe2e909d9
run_stage experiments.structure.bundle_success "${inputs[@]}"
run_stage experiments.structure.grade_bundle_success "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_bundle_success.py tests/test_bundle_success_tables.py
python -B paper/plot_bundle_success.py
```

Protocol e72ffde0, predictions 22835b95, independent grading b374dfc3, checked tables cf429c58. Full grading receipt `238b72a1d43816808fc741015442d844141732486efb00e00b05b49891c3c152`.
