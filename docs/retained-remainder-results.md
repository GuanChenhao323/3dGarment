# S240. Where a single replacement loses the target

[Protocol](retained-remainder.md) · [Counts](../reports/remainder_counts.csv) · [Decision](../reports/remainder_gate.csv)

A successful connected replacement determines a cut of the reference. The inserted panels form a connected block. Only the one or two retained anchors can touch it. On removing that block, the surviving part must agree with the generated host including the positions and flip bits of open seams. If no such split exists, changing the donor ranking cannot fix this host. If there is agreement, we test every compatible donor block needed to find a witness. Temporary rings on the insert record its attachment order. Rooted traversal of the colored successor and partner graph tests equivalence up to panel renaming and cyclic shifts. The final check recompiles each witness through the original action grammar.

## First obstruction among the original misses

Each image appears once per row. The last column counts additional successful replacements that the 64-edit list missed. Signed order ignores free edges, while exact contours preserve them. These checks allow the evaluator to use the answer.

| Population | Endpoint | First already correct | Incompatible remainder | Missing donor block | Representation limit | In list after edit | More outside list |
|---|---|---:|---:|---:|---:|---:|---:|
| 111 unfamiliar contours | Signed |29|10|44|0|11|17|
| | Exact |6|11|72|0|2|20|
| 42 new graphs | Signed |4|5|24|0|1|8|
| | Exact |4|5|27|0|1|5|

All initial misses had legal cuts on both sides. On the 42 new graphs the largest obstruction was absence of a compatible insert in the same 32 neighbors. It affected 24 of 38 initial signed misses. In eight other cases a valid insert existed but was never selected into the list. The registered rule therefore prioritizes how the generator spends its 64 slots. Better selection among the existing 64 cannot recover those eight. A single edit from these donors still leaves 29 designs without a correct signed plan even with unlimited enumeration.

## Replay

Use [S239's server paths and sealed outputs](connected-replacement-results.md#replay). Append `--published` to the module command to check the saved results. First eight `fc8c0231`, full cohort `d683817b`.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_retained_remainder.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.retained_remainder "$star" "$data" "$paired" "$refs"
python -B -m pytest -q -p no:cacheprovider tests/test_retained_remainder_reports.py
```
