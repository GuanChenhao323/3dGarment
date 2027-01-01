# S455. Keeping simultaneous changes together recovers more target graphs in a short list

[Protocol](count-transitions.md) · [Proposals](../experiments/structure/count_transitions.py) · [Independent grading](../experiments/structure/grade_count_transitions.py) · [Scores](../reports/count_transition_scores.csv) · [Decision](../reports/count_transition_gate.csv)

## Changing several counts together

We examined all distinct stitch-count vectors observed for each named panel set in 10,000 training designs. Each ordered pair of vectors gives one change, specified by every affected panel pair and its old and new multiplicities. The Whole dictionary contains 2,598 such changes. Splitting them at disconnected sets of affected panels yields 1,436 distinct Connected actions. Splitting down to one pair yields 170 Single actions. These differences need no annotation of a design history.

At inference we used the panel names and initial counts predicted from the image. A change requires all affected panels to exist and the old counts at all its affected pairs to match. The remaining panels and counts can differ from those of the source design. We ranked changes by summed log count probability differences. Even the best change can have a negative score. For each of the first three we fixed the resulting counts and solved again for masks and edge assignments. Repeated actions shared a solve. An unsuccessful solve consumed its slot.

| Dictionary | Attempts | Compiled | Infeasible | Graph /500 | Signed order /500 | Named program /500 | Graph /111 | Graph /42 | Signed order /42 | Graph /26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | — | — | — | 331 | 323 | 77 | 38 | 8 | 6 | 0 |
| Single | 1,468 | 753 | 715 | 346 | 333 | 77 | 43 | 9 | 6 | 0 |
| Connected | 1,468 | 1,100 | 368 | 357 | 343 | 78 | 47 | 12 | 8 | 2 |
| Whole | 1,440 | 1,081 | 359 | 375 | 359 | 82 | 51 | 14 | 9 | 4 |

The evaluator may select Height or one alternative separately for each metric. Each denominator includes all inputs in that group. The 111 unfamiliar contours, 42 unfamiliar graphs and 26 common stitch-count failures overlap. No search hit its node limit. The action budgets match, while the numbers of eligible actions and feasible completions differ. For Whole, five of the six additional graph matches on 42 had a successful change involving multiple pairs. Five also lay beyond the [S454 pool](count-challenge-results.md). These two sets can overlap. No method recovered a complete named program on 42.

## What was lost before solving?

![Coverage of simultaneous count changes](../paper/count_transitions.svg)

Among 42 unfamiliar graphs, 22 had the correct panel names, of which 15 needed different counts on at least one named pair. Whole could express the entire correction in 12. Only five of these actions reached the first three, and all five compiled. Among 26 common failures, nine had the correct panels. Whole contained every one of the nine exact changes and ranked four within the first three. The remaining 17 require changes to the panel inventory for an exact named solution. The anonymous graph metric permits relabeling and can therefore disagree with named coverage.

On the 500 inputs, 70 needed a count change on an otherwise correct panel set. Whole contained 62 exact actions and retained 41. All 41 compiled. The 21 exclusions identify a ranking problem under this particular budget. Their feasibility is unknown. The loss of coverage when splitting actions suggests that panel-disjoint changes can carry information in combination. The dictionaries differ in support and this comparison cannot isolate causality.

## Choosing one plan

A diagnostic that always takes the first Whole change when available gains 25 graphs and loses 328 on 500. It gains three and loses eight on 42. An infeasible first action counts as failure here. Both Connected and Whole meet the predeclared criterion to test a selector. Keep Height as the deployed prediction. Next test whether comparisons to training images on opposite sides of each proposed change can indicate when to keep it.

## Reproduction

Use the [S450 environment, inputs and run_stage](repeated-presence-results.md#reproduction) with the sealed [S454 scores](count-challenge-results.md#reproduction).

```bash
DRAW=12f18c0e667ee0872ba0f01a9b8a76f478c7f4e5de14335208ac8721963cd490
run_stage experiments.structure.count_transitions "${inputs[@]}"
run_stage experiments.structure.grade_count_transitions "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_count_transitions.py tests/test_grade_count_transitions.py tests/test_count_transition_tables.py
python -B paper/plot_count_transitions.py
```

Protocol d350017a, generation 9301fce3, scoring cb916d84, aggregates 73284fd9. Evaluation receipt `030d3d357445a40c4d2bbc2b92d84167a6a65a16cb526cb2a7db6a24b3ea2448`. Training records, per-image actions, plans and grades remain private.
