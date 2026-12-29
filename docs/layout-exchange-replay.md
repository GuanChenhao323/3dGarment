# Reproduce the within-layout exchange

Use the private [S268 environment](crossed-reader-replay.md) and its upstream archives. The [protocol](layout-exchange.md) fixes the analytic units before grading. The drawing driver reads predictions only. All exchanged coordinates, indexing, rematches and results per target remain in the server home directory.

## Generate

Run from revision `5fa5751d` or with the same study modules. The first command verifies the parent inventory and generates the first eight drawings with all command sources in their groups. Compare the pilot before expanding.

```bash
exchange_draw() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.layout_exchange "$star" "$@"
}
exchange_draw
exchange_draw --published
exchange_draw --full
```

The first eight produced `2a557119187188f6c71e8187c0804214a2da0afd0a575e9be88f3ac862b259d4` and the full crossing produced `0c97f1949075b446c047ea0effe5d3f2a942652c63ff24a0b05ab4dec672d0ef`. Of 1,034 ordered exchanges, 374 change at least one instruction. Over all 500 sources there were 731 distinct command vectors counted once per source drawing, including the original 500. Reuse of projections on those drawings left 177 new solves.

## Evaluate

```bash
exchange_grade() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_layout_exchange "$star" "$paired" "$refs" 0c97f1949075b446c047ea0effe5d3f2a942652c63ff24a0b05ab4dec672d0ef "$@"
}
exchange_grade
exchange_grade --published
exchange_grade --full
```

The grading pilot produced `8c394770f6eb4928ad306ea70362852ad6b26d084571bdfef2fba8db2429a4a0`. For completed archives add `--published` to the full commands to recompute instead of resuming from existing cases. The original score for every repeated target must match S268. Singleton scores come directly from that archive. When two vectors coincide on one drawing the programs must have identical metrics. The driver verifies both properties.

## Read the tables

For target i and distinct source j, each row of the private paths contains (drawing, instructions) from (i,i), (j,i), (i,j), (j,j) in order. Every score is against i. Each donor contributes weight 1/(group size − 1) to the target mean. A group of 13 thus contributes 13 targets, even though the procedure evaluates 156 directed pairs.

Binary outcomes are probabilities in millionths. Divide by 10,000 for percentages or percentage points. Contour distance is in micrometers. For binary outcomes the positive and negative columns report the probability of the two discordant directions. For other quantities they give the average positive and negative parts of the difference. They are computed before averaging donors. Positive always means a larger number for the original. For failures and distances a smaller number is preferable.

The paired bootstrap draws 53 whole layout groups with replacement and divides each resampled sum by its actual number of targets. All metrics, arms and interaction terms share the same draws. Repeated layouts are identified from predictions. Membership can depend on design difficulty. This comparison does not estimate the effect of changing topology on singleton layouts.

## Verify the release

The full grading receipt is `36b04867dc9a130f31bb9fa65dbdbee328e24fc7eb92fe363802afd6cbc21a44`. The [reciprocal audit](../experiments/structure/audit_layout_exchange.py) checks intrinsic metrics in reversed target pairs, computes exact rational target averages on the repeated layouts and compares the three regenerated tables.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_layout_exchange "$star" 36b04867dc9a130f31bb9fa65dbdbee328e24fc7eb92fe363802afd6cbc21a44
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_exchange_stats.py tests/test_layout_reciprocity.py tests/test_layout_exchange_reports.py tests/test_layout_exchange_plot.py
```

Regenerate the figure using `python -B -m experiments.structure.plot_layout_exchange`. The [results](layout-exchange-results.md) and aggregate tables require no private cases to read.
