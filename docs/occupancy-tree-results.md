# Local co-occurrence seldom changes the correct graph

[Protocol](occupancy-tree.md) · [Planner](../scripts/plan_occupancy_tree.py) · [Evaluation](../scripts/grade_occupancy_tree.py) · [Counts](../reports/occupancy_counts.csv) · [Paired effects](../reports/occupancy_effects.csv)

**Do not advance Local to more fits.** The original Typed Sum planner and all four modifications returned plans on all 500 development images. We used one fit (1212). The 111 unseen signed contours include the 42 novel panel multigraphs.

| Added evidence | Graph /500 | Full /500 | Graph /111 | Signed order /111 | Exact contour /111 | Full /111 | Exact and full /111 | Graph /42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 308 | 113 | 29 | 24 | 5 | 2 | 0 | 5 |
| Local | 310 | 112 | 30 | 25 | 5 | 2 | 0 | 6 |
| Shift | 308 | 110 | 28 | 23 | 6 | 2 | 0 | 5 |
| Global | 314 | 112 | 32 | 26 | 7 | 3 | 1 | 6 |
| Unary | 311 | 114 | 29 | 25 | 7 | 3 | 1 | 4 |

Graph permits anonymous panel assignment, keeping multiplicity and self joins. Signed order also requires cyclic order of sewn edges and flips. Exact contour adds every free position. Full requires all operations, donor choices and numerical values under one signed-order assignment. These checks precede continuous geometry.

After eliminating constant, identical and complementary indicators, 36 panel and 70 external pair variables contributed 105 tree edges. Local changed the action sequence on 28 designs. Four gained the correct multigraph and two lost it (+0.4 percentage points, paired 95% interval −0.56 to +1.43). One previously correct full instruction set was lost and none gained. On the 111, Local changed ten sequences and gained one graph without losing any, below the three required. It recovered two of 76 wrong stitch counts while spoiling one of 35 correct counts. Global recovered seven of those 76 counts, including four correct graphs. The controls' results preclude attributing an advantage to image-specific co-occurrence.

Global and Unary recovered the same single unseen exact contour with full instructions. They selected identical options and commands there. That panel graph occurred in training. No arm recovered even all operation types under signed order on any of the 42 novel graphs. We therefore follow all five policies through [geometric verification](occupancy-execution.md) without promoting either control on this evidence alone.

## Replay

Use the [Typed setup](typed-links-results.md#replay), the [retrieval archive](connected-donors-results.md), and [joint instruction verdicts](joint-command-choice-results.md). Run from the research checkout with one CPU thread. Each input list and original prediction is checked against its saved digest. The planner reconstructs the original option costs and verifies the readout. The grader requires the complete 500-prediction receipt even for its pilot.

```bash
nice -n19 "$py" -B -m pytest -q -p no:cacheprovider tests/test_occupancy_tree.py tests/test_continuous_contacts.py
twice scripts/plan_occupancy_tree.py "${d[@]}" "$paired" "$star"
twice scripts/grade_occupancy_tree.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_occupancy_tree.py "$star" "$paired" "$refs" --published
```

The planner's `--replay` option recomputes saved choices. The counts table reports design totals. Changed compares the compiled anonymous action sequence, roster compares named panel sets and occupancy compares all named presence bits including loops. An assignment may change names without changing its action sequence. The effects table compares Local against each listed control. The 95% intervals are percentiles of 10,000 paired bootstrap draws of whole reference contour groups, with design weights within each draw. The 76 count misses are a subset selected on Base, so their gains cannot estimate a population effect.
