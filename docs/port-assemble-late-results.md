# Deferring agreement makes more graphs possible than the image score selects

[Protocol](port-assemble-late.md) · [Counts](../reports/port_assemble_late.csv) · [Decision](../reports/port_assemble_late_gate.csv) · [Availability](port-agreement-results.md)

For each design the selector chooses exactly one assembly. We keep the Typed predictions in each S71 list and maximize the sum of their original panel option scores, dropping all diversity rewards. The control requires the two endpoints to agree on the directed operation. The intervention allows disagreement during search. The same local image reader supplies the final operation per stitch in both arms. Neither search uses target geometry or annotations.

| Inputs, Typed Named | Graph before | Graph after | Newly possible | Newly possible and selected | Exact contour before and after |
|---|---:|---:|---:|---:|---:|
| All 500 | 315 | 317 | 29 | 2 | 185 |
| 111 unfamiliar contours | 24 | 26 | 15 | 2 | 3 |
| 42 unfamiliar graphs | 3 | 4 | 7 | 1 | 1 |

The subsets overlap. Each row includes every case, with no search limit reached. On all 500 the score strictly increased on 80 designs. Only three changed their multigraph up to renaming and only six changed the cyclic boundary. Two multigraphs changed from incorrect to correct, one remained incorrect. No exact contour was gained or lost. This endpoint concerns discrete boundaries, stitches and flips. It does not check continuous coordinates.

On unfamiliar graphs, ten designs obtained a higher score, only one changed its multigraph, and that one recovered a newly reachable graph. The secondary Profile experiment also recovered one of seven despite raising scores on 13. Neither result should be added to the other. The availability of 16 correct graphs under Named in S72 is a reference-assisted upper bound. The actual selection result is four.

The primary comparison misses both novel recovery requirements. Do not send this variant to geometry or simulation. Deferral relaxed the combinatorial restriction, but optimizing the old panel score rarely changed connectivity. This motivates evaluating a score trained to distinguish alternative partners for the same image. The present observations do not establish whether the remaining choices are visually identifiable.

## Reproduction

Use the [server setup](port-panel-results.md#replay). To regenerate decisions first run the prediction stage with `--first`, then without a flag. Repeat that sequence for grading only after all outputs are sealed. The last line checks original hashes and reconstructs the reports from private receipts.

```bash
"${cpu[@]}" "$s/assemble_late.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_assemble_late.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/check_port_studies.py" "$ft" "$star" "$paired" "$refs"
```
