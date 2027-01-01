# S450. When a group disappears, can the image still identify it?

[Protocol](repeated-presence.md) · [Counts](../reports/repeated_presence_scores.csv) · [Paired changes](../reports/repeated_presence_pairs.csv) · [Group sizes](../reports/repeated_presence_blocks.csv) · [Decision](../reports/repeated_presence_gate.csv)

## Repeated choices

Of 277 panel and contact slots, 110 distinct presence groups emerged from the 10,000 training rows. Of these groups, 63 contained more than one slot. All 500 development references respected the co-occurrences. Height split at least one group on 12 images, Whole on 17, Presence on 16 and Permuted on 23. A split can involve a contact without a missing panel.

We replayed the frozen image model with the same vocabulary and coverage equations. Whole divides every score in a group by its size. Presence discounts only the log odds of selecting a nonempty option. Permuted redistributes Whole's weights within each slot type. Each policy returned 500 legal plans. Matching the anonymous multigraph requires self seams and multiplicities. Signed order also requires the cyclic order of sewn edges and flips. The named program grade checks the assigned seam addresses and their commands separately.

| Policy | Named sets /500 | Graph /500 | Signed /500 | Named programs /500 | Graph /111 | Graph /42 | Signed /42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height | 386 | 331 | 323 | 77 | 38 | 8 | 6 |
| Whole | 389 | 331 | 323 | 79 | 35 | 7 | 5 |
| Presence | 387 | 338 | 330 | 77 | 40 | 9 | 7 |
| Permuted | 385 | 327 | 318 | 74 | 33 | 5 | 5 |

Whole changed 68 layouts. It gained seven graphs and lost seven on the full set. The paired 95% interval over 325 reference contour groups was −1.48 to +1.51 percentage points. On training-unseen graphs it lost one and gained none. This misses the registered threshold of ten and keeps Height as the control. Presence's nine graph matches are exploratory. All four policies missed the named commands on all 42 and the graph on all 26 common stitch-count failures.

## What was missing?

| Development subset | Missing named panels | Single required member | Partial omissions | Panels in complete omissions | Complete events | Positive pooled score | Positive panel score |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 253 | 26 | 5 | 222 | 99 | 13 | 19 |
| Unfamiliar contours, 111 | 123 | 20 | 1 | 102 | 46 | 6 | 7 |
| Unfamiliar multigraphs, 42 | 49 | 8 | 1 | 40 | 19 | 0 | 1 |
| Common count misses, 26 | 41 | 6 | 1 | 34 | 16 | 0 | 1 |

Rows overlap. No reference panel fell outside the named slots. On the 42, Height missed 18 pairs and one group of four. For all 19 events the sum of the panel and contact log odds was nonpositive. Dropping contacts made just one sum positive. The sum measures preference before enforcing endpoint constraints. The individual scores can depend on one another and the sum is uncalibrated.

## Can a low score still point to the right group?

In a [retrospective check](../reports/repeated_presence_ranks.csv), we ranked every group containing at least two panel slots and no panel selected by Height. For each image we sorted the groups by mean log odds, breaking ties by their training index. We also replaced the scores with those of the next image, wrapping at 500, while keeping the eligible groups fixed. This single shift is a descriptive control. Reference data identify hits only after ranking.

| Subset | Images with omissions | Events | All slots top 1 / top 3 | Panels top 1 / top 3 | Shifted panels top 1 / top 3 |
|---|---:|---:|---:|---:|---:|
| All 500 | 79 | 99 | 60 / 94 | 61 / 94 | 14 / 36 |
| Unfamiliar contours | 35 | 46 | 23 / 41 | 25 / 41 | 9 / 21 |
| Unfamiliar multigraphs | 14 | 19 | 8 / 17 | 10 / 17 | 2 / 8 |
| Common count misses | 12 | 16 | 7 / 15 | 9 / 15 | 1 / 6 |

On the 42, the panel scores placed all omitted groups in the first three on 12 of the 14 affected images. One of the 14 already had a correct anonymous graph despite a named omission. The ten correct first choices all came from images with incorrect graphs. Only ten of the 42 first proposals recover a wholly missing named group. The other 32 illustrate the cost of always taking the first proposal. A correct suggestion can also leave wrong masks, partners or multiplicities.

The next useful test is whether imposing one of these candidates and re-solving for the other variables can recover a complete graph. Include the original plan and count how many of the 34 graph failures are recoverable with the three alternatives. An evaluator selecting by the reference would measure availability alone. Autonomous selection would still need a rule that preserves correct plans. No coordinates or 3D assemblies were evaluated here.

## Reproduction

Use the [S428 environment and inputs](band-degree-totals-results.md#reproduction) on one CPU thread on the research server. Use the committed tables for the final replay. Prediction and grading keep one indexed file per image in the private archive. The retrospective readout recomputes rankings directly from those files.

```bash
DRAW=f2c2e39101e58bee9b0b6405050aa17e38a9aa47e0589667322d28be68a53ff8
GRADE=4786470efee23d2f849581aa5167d5ceaebc7859173516611907e21f3985a49c
run_stage() {
  for flags in "" "--published" "--full" "--full --published"; do
    python -B -m "$@" $flags || return 1
  done
}
run_stage experiments.structure.repeated_presence "${inputs[@]}"
run_stage experiments.structure.grade_repeated_presence "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m experiments.structure.rank_repeated_presence "$ROOT" "$GRADE"
python -B -m experiments.structure.rank_repeated_presence "$ROOT" "$GRADE" --full --published
python -B -m pytest -q -p no:cacheprovider tests/test*repeated_presence*.py
```

Protocol 84cc9919, predictions cca274d1, independent evaluation 334eb0e7, checked aggregates 0e82e6a6, retrospective ranking 855d49d9. The first ranking pilot at b0265bfa failed when unpacking the aggregate rows. The second pilot exposed inconsistent labels for shifted scores. The corrected version checks designs with multiple omissions in a unit test. This affected only the retrospective table.
