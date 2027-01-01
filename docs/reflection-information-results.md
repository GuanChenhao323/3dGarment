# S476. Separating panel identity, count and mirror correspondence

[Protocol](reflection-information.md) · [Decoding](../experiments/structure/reflection_information.py) · [Grades](../reports/reflection_information_scores.csv) · [Paired changes](../reports/reflection_information_pairs.csv) · [Decisions](../reports/reflection_information_gate.csv)

## Which information changed the prediction?

We supplied positive declarations from the reference that fell under a supported S472 rule. The 969 eligible declarations out of 1,384 covered 303 of 500 designs. This included 149 of 211 on 33 of 42 unfamiliar graphs. Even the selection of panel names leaks that their reference size is supported. Every intervention below is **reference-assisted**. No arm received target stitches, free positions, donor or amount. Each minimizes the same image regret conditional on the disclosed facts. A correct plan can cease to be optimal after disclosure. This experiment estimates the effect of providing information to this decoder, without estimating how well it can be predicted.

| Inputs supplied | Plans changed | Correct panel set | Graph | Signed order | Type | Direction | Sewn full | Exact full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height image alone | 0 | 386 | 331 | 323 | 211 | 201 | 119 | 78 |
| Roster of required panel names | 32 | 405 | 333 | 324 | 210 | 200 | 119 | 78 |
| Shared count from training support | 78 | 406 | 343 | 333 | 212 | 202 | 120 | 82 |
| Count fixed to reference | 121 | 407 | 369 | 354 | 224 | 213 | 124 | 88 |
| Coupled masks and partners at that count | 123 | 410 | 380 | 362 | 227 | 216 | 125 | 89 |

All counts use 500 as denominator. No solver rejected an input. Exact full includes positions of free edges. Roster fixes presence without forbidding any other panel. Shared additionally specifies the pairs and restricts each pair to one of its common supported counts. Count fixes that choice. Coupled adds reversed masks and mirrored partners together, so its increment cannot isolate the contribution of the partner constraint.

Giving names alone removed 108 panel omissions while adding only one net correct sewing order. The biggest single increment in orders came from revealing the exact count (+21 over Shared, 95% paired interval +2.43 to +6.30 percentage points). Coupled recovered eight more orders (+0.59 to +2.83 points) and one more numerical program. Against Height the entire assisted stack gained 39 orders and lost none, with six numerical gains and no losses. None of the three incremental comparisons reached the five additional sewn programs required for expanding a predictor, and none improved numerical success on unfamiliar graphs.

## What happened on the unfamiliar cases?

Among 111 unfamiliar contours the ordered count rose from 32 to 45 but sewn full remained 5. Among the nested 42 unfamiliar graphs, correct orders were 6, 7, 9, 13 and 13. The two inputs that [lost their order in S475](reflection-decoder-results.md) retained both the signed order and the free edge positions under all four interventions. Only one of the 13 Coupled orders recovered all types and that plan failed the donor test. The [instruction coverage check](reflection-support.md) tests whether the existing candidates can resolve this failure.

## Reproduction

Reuse the [S475 environment](reflection-decoder-results.md#reproduction), including the original eight-item inputs array and the same reference file. Each command runs pilot, replay, full and replay. Supply the prediction receipt to the evaluator.

```bash
DRAW=dbd0e3de16bfd19c6283cbff60b54c9e735370cc79f4af548978b9e1b6d5339d
run_stage experiments.structure.reflection_information "${inputs[@]}" "$REFS"
run_stage experiments.structure.grade_reflection_information "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_reflection_information*.py
```

Protocol c06437c3, decoding 25fe6ab8, grading 929b9294, checked aggregates 07f48be6. Full grading receipt `6050d6b4956c162e64f26e037dc3f1e8af523fa952805807c596d33948210a6d`.
