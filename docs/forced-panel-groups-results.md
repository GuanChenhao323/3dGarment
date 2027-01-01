# S451. Forcing a plausible group fixes two unfamiliar graphs

[Decision rule](forced-panel-groups.md) · [Pre-solve inventory audit](forced-panel-scope.md) · [Counts](../reports/forced_panel_scores.csv) · [Gains and losses](../reports/forced_panel_effects.csv) · [Decision](../reports/forced_panel_gate.csv)

**Keep the original plan.** Of 34 Height graph failures among 42 training-unseen multigraphs, only two had a correct alternative. The same two also recovered signed order. The [registered threshold](forced-panel-groups.md) required three additional graphs and two signed orders before investing in selection. The named programs remained wrong on all 42.

![Automatic replacement and the best available plan, followed by the first failure among true group insertions](../paper/forced_panel_groups.svg)

## Free choices after insertion

For every image, use the [S450](repeated-presence-results.md) ranking by mean panel log odds among groups with no selected panel. For each of the first three groups independently, add a single equality to the binary program. The sum of skip variables on the group's panel slots must be zero. Contact slots stay free, even for contacts in that same training group. All other panels may enter or leave. Subtracting the minimum nonempty cost within each forced slot shifts all feasible plans by the same constant. The solver checks every resulting plan against the original costs and cover constraints. The original model reads out commands at its newly generated addresses.

All 1,500 alternatives compiled. The solver saw neither the original references nor which inputs had errors. Choosing the first alternative unconditionally changed the number of correct graphs from 331 to 47 on 500, with 21 gains and 305 losses. On 42 it gained one and lost seven. In the following table, each entry counts designs where at least one candidate succeeds for that criterion. Every row includes Height. The evaluator can select different plans for different columns.

| Available alternatives | Graph /500 | Signed /500 | Named /500 | Graph /111 | Graph /42 | Signed /42 | Contour /42 | Named /42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None |331|323|77|38|8|6|4|0|
| First |352|343|78|45|9|7|5|0|
| First two |356|347|79|46|10|8|6|0|
| All three |357|348|79|46|10|8|6|0|

The full [overlap table](../reports/forced_panel_overlap.csv) separates correct Height cases from misses covered by another [S335 model](graph-proposal-votes-results.md) and cases missed by all five. Ten of the 26 additional graph matches on 500 lay outside the earlier five-model pool. Both new matches on 42 lay outside it and also fell among the 26 designs for which [seven earlier readers](degree-selection-results.md) all missed the stitch count. The five-model pool covered 12 of 42. Including the three forced plans would bring availability to 14. That number uses reference labels and additional compute.

## Why a correct suggestion can still fail

The [17 correct suggestions](../reports/forced_panel_causes.csv) on 42 refer to attempts, with up to three per design. Eight attempts still had too few panels and one had too many. The remaining eight had the correct named inventory. Among the eight correct inventories, four had too few stitches and two had too many. Only two reached the correct graph. One attempt out of the 17 displaced a previously present, required panel.

For the [six stitch-count failures](../reports/forced_panel_residuals.csv) on distinct images, count the absolute difference in stitch multiplicity per unordered pair of named panels, including self seams. This gives 29 missing and 15 extra stitches. Seven errors crossed the inserted group boundary, none were internal to the group, and 37 involved two endpoints outside it. Of those 37, 34 were unchanged from Height, one arose on a previously correct panel pair and two remained on previously wrong pairs with a changed count. Five designs had all their residual errors outside the inserted group. In four, every residual error was unchanged. The named comparison localizes count errors. It does not measure flips or preserve equivalence under renaming.

A useful follow-up should test whether the original panels can change the number and placement of their stitches while retaining correct components. The six cases motivate that intervention but cannot serve as its only test population. No drawing, projection, fabric simulation or reserved evaluation entered S451.

## Reproduction

Use the same private ROOT, PAIRED, REFS, one-thread environment, inputs array and run_stage function as [S450](repeated-presence-results.md#reproduction). Run each stage on the first eight, replay, then all 500 and replay. The final replay checks the published tables. The two follow-up scripts read sealed archives in index order. The private archive stores case ranks, input hashes, groups, plans and grades.

```bash
DRAW=a572ee2015c4ee530ae3ef7e397b9f34a6b9c09273a90e8f8173a4b283159e61
GRADE=b6ce968d802afd336c5ff74a0cde2c0040d3cc82f77f1de88eb7e9b541a64220
run_stage experiments.structure.forced_panel_groups "${inputs[@]}"
run_stage experiments.structure.grade_forced_panel_groups "$ROOT" "$PAIRED" "$REFS" "$DRAW"
for f in "" "--full --published"; do
  python -B -m experiments.structure.cross_forced_panel_groups "$ROOT" $f
  python -B -m experiments.structure.cross_forced_panel_groups "$ROOT" --receipt "$GRADE" $f
  python -B -m experiments.structure.explain_forced_panel_groups "$ROOT" "$PAIRED" "$REFS" $f
done
python -B paper/plot_forced_panel_groups.py
python -B -m pytest -q -p no:cacheprovider tests/test*forced_panel*.py
```

Protocol 4bb94cc3, generator cef7512b, independent grader 0eed1ad1, overlap e8836f89, main tables 50a6589a, residual counts 99008dbf. The overlap and multiplicity analyses are descriptive. No per-design files are published.
