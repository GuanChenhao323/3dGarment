# S230. Nine image votes selected only two of the twenty newly available orders

[Protocol](count-vote.md) · [Implementation](../experiments/structure/count_vote.py) · [Single choices](../reports/count_vote_scores.csv) · [Differences](../reports/count_vote_pairs.csv) · [Decision](../reports/count_vote_gate.csv)

The [list experiment](count-frontier-results.md) allowed a reference to choose a proposal. Here each of nine frozen variants cast a vote for its own predicted total stitch count. We returned one proposal per image, breaking ties by list order. We used the same nine votes for all three lists. The Joint first baseline uses no extra votes. We saved every choice before joining it to the earlier per-candidate grades.

| Method, 500 images | Changed first choice | Count | Graph | Signed order | Exact | Program | Signed order available |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint first |0|327|316|301|177|100|301|
| Original with votes |48|339|327|311|186|101|350|
| Degree with votes |54|340|327|310|185|101|353|
| Distinct with votes |58|339|328|311|188|100|366|

Distinct gained 20 signed orders and lost ten against the first proposal (+2.0 percentage points, 95% paired interval 0 to +4.2). Against voted Original it gained two and lost two (−0.8 to +0.8 points). Against voted Degree it gained four and lost three (−0.8 to +1.2 points). One fewer complete program passed against either voted control. Among unfamiliar contours the selected signed count fell from 29 to 28 against first. All three voted lists selected five signed orders on 42 novel graphs and recovered no complete programs.

## Why the gain disappeared

Of the 20 designs for which only Distinct offered a signed hit in the comparison with Original, nine received a vote for the corresponding count. Two were selected. The other seven lost the vote or the tie break. The remaining 11 had no support for the required count. A zero-vote proposal can win only at the first position, shared by both lists, so it cannot win one of these 20. None of the four designs where only Original had a signed hit succeeded under its vote. Both losses against voted Original therefore came from designs where both lists contained a signed hit.

With Original, 314 images had a signed witness at the selected count and 311 selected that witness. With Degree the counts were 314 and 310. Distinct has just one proposal at a given count. Of 366 available signed hits, 343 had at least one supporting vote and 311 were actually selected. Changing how to break ties between proposals **at the same count** cannot recover the remaining 55 on that list.

The selection test failed all three advancement conditions. Do not move the voting policy into the geometric pipeline. Test evidence independent of the nine hard choices. The absence of a vote does not establish that the image lacks that evidence.

## Replay

Use the [search environment](count-frontier-replay.md), the previous [nine-model records](interface-split-results.md) and the sealed S174 scores. The prediction process reads only blind archives. The second invocation with `--grade` reads the sealed selections and the per-proposal grades, verifies each choice and cross-checks the earlier 20 and four cases.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_count_vote.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.count_vote "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.count_vote "$star" --grade
python -B -m pytest -q -p no:cacheprovider tests/test_count_vote_reports.py
```

For a published replay append `--published` to both module commands. Selection digests `2a39abf5` and `6de76622`. Evaluation digests `3c21fc76` and `b5953359`.
