# S239. Replacing a connected block rarely recovers a new graph

[Protocol](connected-replacement.md) · [Coverage](../reports/block_scores.csv) · [Paired changes](../reports/block_pairs.csv) · [Search effort](../reports/block_limits.csv) · [Decision](../reports/block_gate.csv)

The host is the image planner's original Joint layout. We kept the host alongside up to 64 replacements, retaining images for which no replacement was possible. Each edit used a discrete training layout from the same 32 nearest images. Serial exchanges a prefix or suffix. One replaces a connected group touching one retained panel. Two allows up to two such panels and matches cyclic attachments and flip bits. Shift changes only which image supplies the neighbor list. We sealed all six banks before scoring. The grader reconstructed each candidate from the host, training layout and edit record. No training coordinates or design names entered the new streams.

## Coverage with reference selection

Each column allows a separate choice of output using the reference. Signed order checks sewn positions, cyclic order and flips up to consistent panel renaming. Exact also retains every free edge. Neither checks coordinates, donor directions or amount predictions.

| Bank | Signed / 500 | Exact / 500 | Signed / 111 unfamiliar | Exact / 111 | Graph / 42 novel | Signed / 42 | Exact / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint first |301|177|29|6|6|4|4|
| Serial, 4 |329|222|35|7|6|4|4|
| Two, 4 |327|207|34|6|6|4|4|
| Serial, 64 |366|269|44|13|9|8|7|
| One, 64 |302|178|30|6|6|4|4|
| Two, 64 |369|255|40|8|7|5|5|
| Shifted Serial, 64 |304|180|29|6|6|4|4|
| Shifted Two, 64 |305|180|30|6|6|4|4|

On the 42 new graphs Serial and Two each filled all 2,688 replacement slots. Neither improved signed coverage at four edits. At 64, Two gained zero and lost three signed hits against Serial. It gained one against shifted Two. The same single new signed success was outside the [four distinct-count plans](count-frontier-results.md), compared with four for Serial. Two failed all four prespecified conditions. We did not train a selector.

The comparison on all 500 is different. Two gained 19 and lost 16 signed matches against Serial, a change of +0.6 percentage points (95% bootstrap interval −1.88 to +3.10 across 308 generated plans). On exact contours it gained 28 and lost 42. Its 27,133 distinct replacements exceeded Serial's 20,069. One generated none for 431 images. The methods have equal maximum list sizes, with different search costs and actual counts. The shifted retrieval tests also change how many edits can be formed.

The [remainder test](retained-remainder.md) asks whether more search could overcome the fixed part of the original drawing.

## Replay

Use [the research environment and paths](sewn-spacing-replay.md) through the paired directory variable. The original plans, Plain model, training structures and S174 and S230 archives must remain on the server. Rerunning predictions on sealed outputs requires `--published` together with `--full`. Append `--published` to the grading module for published verification. Run the three grade tests separately from generation if reproducing the original sequence.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_connected_blocks.py tests/test_predict_connected_blocks.py tests/test_grade_connected_blocks.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_connected_blocks "$ft" "$data" "$serial" "$plain" "$paired" "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_connected_blocks "$ft" "$data" "$serial" "$plain" "$paired" "$star" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_connected_blocks "$star" "$data" "$paired" "$refs" 22838599043800c66af30fdd710d3eda0e230affd59cd1c5b17b724f2dd3d68a
python -B -m pytest -q -p no:cacheprovider tests/test_connected_block_reports.py
```

First eight and full predictions `d38341c0` and `22838599`. Grades `69ecc9ee` and `77aa20c9`. Paired differences and interval endpoints are in parts per million.
