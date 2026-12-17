# Recoverable connections remained unselected

[Selection protocol](second-choice.md) · [Required choices](../scripts/required_choices.py) · [Blind solver](../scripts/second_choice.py) · [Independent grade](../scripts/grade_second_choice.py)

## Where the correct connections were hiding

In the [anonymous feasibility experiment](local-recombination-results.md), 12 new panel graphs became possible when we included the second highest scoring option in each group of each model. One became possible by expanding panel masks alone. None became possible by expanding pair choices alone. The other 11 required both. All 11 came from the 28 novel graphs where no original proposal had both totals correct.

For a second diagnostic we took a feasible witness per newly reachable graph and individually disabled each new option it used. If removing that option makes the target infeasible, every successful assignment needs it. An option absent from the witness cannot be mandatory. Across these 12 designs we identified 26 mandatory panel choices and 52 mandatory link choices, including two and nine absences respectively. Eleven designs had multiple mandatory choices. A family can be necessary even when its individual members are interchangeable. These [interventions](../reports/required_choices.csv) use references only to test feasibility.

## What the image scores selected

All three methods see the same nine fitted classifiers. Restricted and Sum minimize summed regret using the smaller and larger menus respectively. Bottleneck minimizes worst local regret on the larger menu and resolves ties by summed regret. All plans reached the exact-cover solver and all 500 per method were valid.

| Rule | Both counts | Graph | Oriented order | Exact contour | New graph hits / 42 | Added opportunities / 12 |
|---|---:|---:|---:|---:|---:|---:|
| Restricted |341|332|317|191|7|0|
| Sum |341|332|317|191|7|0|
| Bottleneck |339|330|318|192|7|0|

Sum selected no additional second-choice option on any image. Bottleneck used 12 additional options on five images and required a tie-breaking solve beyond the peak optimization on 55 images. The latter changes in the objective can also change choices already allowed by Restricted. Relative to Sum it gained five graphs and lost seven (−0.4 percentage points, 95% design interval −1.8 to +0.8, graph interval −1.80 to +0.95). It gained six exact contours and lost five. All three recovered the same seven novel graphs. Among the 12 newly reachable targets, one used additional choices under Bottleneck. None got both totals correct.

The conditional image reader recovered 72 complete programs on Sum and 73 on Bottleneck at matching names and edge indices. The corresponding conditional mode recovered 66 and 65. None recovered an entire program on the 42 new graphs. These labels precede coordinate generation. Neither comparison reached its gate for drawing. The nine-classifier cost also precludes interpreting the absolute counts as a matched single-model gain.

[Outcomes](../reports/second_scores.csv) · [Paired differences](../reports/second_pairs.csv) · [Decisions](../reports/second_gates.csv). The new column counts action streams different from every original stream. It does not establish novelty of the anonymous graph. Extra counts selected options added by the second rank. Used counts images with at least one.

## Replay

Use the [original private environment](typed-links-results.md#replay) after [menu construction](local-recombination-results.md#replay). The blind solver consumes predictions and features only. The first two target-aware runs below are separate from selection. Run twice only on fresh archives. For existing results use the published checks.

```bash
twice scripts/second_choice.py "${d[@]}" "$star"
twice scripts/required_choices.py "$star" "$paired" "$refs"
twice scripts/grade_second_choice.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/required_choices.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/grade_second_choice.py "$star" "$paired" "$refs" --published
```
