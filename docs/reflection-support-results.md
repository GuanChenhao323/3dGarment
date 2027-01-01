# S477. Available instructions on a fixed sewing order

[Protocol](reflection-support.md) · [Implementation](../experiments/structure/reflection_support.py) · [All counts](../reports/reflection_support_scores.csv) · [Decision](../reports/reflection_support_gate.csv)

For each plan we rechecked the [S460 inventory](transition-amounts-results.md) of 3,207 address-specific labels. Every answer-assisted test selects one legal typed code per bundle and an intact vector of amounts for that code. Matching must preserve one correspondence across the whole design. Local vectors retain their address. Shared also admits training vectors at other addresses with the same ordered code. Both retain medians. No new panel, stitch or flip is permitted. The menu columns use reference selection.

| Input | Correct order | Emitted full | Menu, directed | Menu, median | Menu, local | Menu, shared |
|---|---:|---:|---:|---:|---:|---:|
| Height, image only | 323 | 119 | 309 | 131 | 279 | 309 |
| S475 Joint, image only | 323 | 119 | 309 | 131 | 279 | 309 |
| S476 Coupled, supplied counts and pairs | 362 | 125 | 348 | 138 | 306 | 348 |
| Coupled, new orders only | 39 | 6 | 38 | 7 | 27 | 38 |

The first three rows are out of 500. The last row restricts to the 39 designs that gained a correct order over Height. Of these, 15 had the right emitted types and 14 had all donor decisions correct. Of the 38 with a legal set of directed instructions, every one also had a shared numerical witness.

## Unfamiliar graphs

| Input | Correct order / 42 | Emitted types | Emitted directions | Any directed choice | With local amounts | With shared amounts |
|---|---:|---:|---:|---:|---:|---:|
| Height | 6 | 0 | 0 | 5 | 2 | 5 |
| Joint | 4 | 0 | 0 | 3 | 1 | 3 |
| Coupled | 13 | 1 | 0 | 11 | 5 | 11 |

For all three plans, even an answer-assisted choice among labels with fixed medians gave zero complete numerical programs on this subset. Among the seven new Coupled orders, six have a complete shared witness. None of those six were chosen unaided. Thus the observed failure is partly a choice problem even with the original Height plan. A predictor must choose both the labels and the amounts. The [next test](layout-reader.md) uses the entire generated plan as evidence and returns to autonomous Height.

## Reproduction

Use the [S475 environment](reflection-decoder-results.md#reproduction) and [S476 archives](reflection-information-results.md#reproduction). One CPU thread suffices. The check reconstructs the candidate pools from the original private training records and compares every Height outcome with S460.

```bash
run_stage experiments.structure.reflection_support "$ROOT" "$PAIRED" "$REFS" "$DATA"
python -B -m pytest -q -p no:cacheprovider tests/test_reflection_support_tables.py
```

Protocol e59afe6c, measurements ca7a812f, checked aggregates 913548ca. Full receipt `9594c6f44ba24f05dc4ffb30ac3fb21a7c2e4ab8288af3a5880e8523737236c7`.
