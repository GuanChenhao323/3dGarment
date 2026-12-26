# S249. Even favorable layouts leave most numerical commands out of reach

[Protocol](height-vocabulary-limit.md) · [Count errors](../reports/height_count_cross.csv) · [Coverage](../reports/height_vocabulary_limit.csv) · [Search](../experiments/structure/height_vocabulary.py)

The image generator issued the wrong number of stitches on 34 of the 42 new panel graphs. We let the reference choose a different layout from the entire training vocabulary. With the original image reader, only **one of the 34** could then issue a complete program. We had required 17 to justify changing structure alone. We did not test whether this one candidate has feasible coordinates.

## What the original generator counted

Here a stitch is one pair of edges. All 500 designs produced a plan. No design had the right stitch total with the wrong panel total. The converse failed on 71 designs overall, including 16 on the new graphs. Errors in opposite directions occur in different designs. The three rows overlap.

| Images | Too few stitches | Correct | Too many | Sum of absolute errors | Wrong stitch count despite correct panel count |
|---|---:|---:|---:|---:|---:|
| All 500 | 107 | 340 | 53 | 726 | 71 |
| Unfamiliar contours 111 | 50 | 41 | 20 | 315 | 29 |
| New graphs 42 | 23 | 8 | 11 | 167 | 16 |

## Search with the reference available

Each column counts designs with at least one compatible program. Image freezes the predictions at every possible local decision. Mode uses training frequency. Any can select a different training vector on each panel pair. These three keep the original numerical medians and require agreement within 3 mm on each independent receiver. The last two columns require the type and the donor but waive numerical agreement. A witness can differ across columns.

| Original stitch count on new graphs | Image | Mode | Any | Image roles | Any roles |
|---|---:|---:|---:|---:|---:|
| Incorrect, 34 | 1 | 0 | 3 | 11 | 33 |
| Correct, 8 | 0 | 0 | 1 | 2 | 8 |
| Total, 42 | 1 | 0 | 4 | 13 | 41 |

The [previous ordered search](ordered-dictionary-results.md) found 3 complete programs and 39 directed role programs. Permitting arbitrary reassignment of edges, ignoring flips and dropping isolated panels increased these counts to 4 and 41. Even under the broader comparison, 37 of 42 had a role solution but no numerical solution. Conversely, even perfect amounts could cover at most 13 with the current image reader choosing the roles. A gain on either axis alone is insufficient for broad coverage.

## Why the absence of a program matters

A candidate induces a binary choice of mask for each participating reference panel, with each training slot used at most once. On each occupied panel pair it selects one bundle of the required multiplicity. A bipartite matching checks all parallel instructions at once. For self seams the two ends can be exchanged. Alternatives consuming exactly the same ports on the same slots are interchangeable after that check. Every chosen port must be covered exactly once, including both ends of each self seam. The sum of boundary sizes plus one delimiter per panel cannot exceed 320. None of the reference programs exceeded 128 stitches, so even opening all of them before the first close respects the live-pointer limit.

Every admissible program supplies a solution of these equations. We removed options without local support, then solved binary feasibility with one thread and a 2,000-node cap. We checked each integral solution against the equations, recompiled its original action sequence, decoded the emitted instructions and repeated the independent assignment test. All 210 searches resolved. An impossible case excludes a complete program within these choices. A feasible case says nothing about fidelity, physical assembly or the ability to find that program from the image alone.

## Reproduction

Use the training and image archives in [S243](height-routing-results.md#replay), the [supervision grades](height-supervision-results.md) and the [server setup](height-study-replay.md). The first four new graphs occur in the first 57 images. Replay that prefix before the full run. The rerun checks every prior row including witness choices. Keep the generated files private.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_height_vocabulary.py --tb=short
PYTHONHASHSEED=1510 taskset -c 27 "${cpu[@]}" -m experiments.structure.height_vocabulary "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs"
PYTHONHASHSEED=1511 taskset -c 27 "${cpu[@]}" -m experiments.structure.height_vocabulary "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" --published
PYTHONHASHSEED=1512 taskset -c 27 "${cpu[@]}" -m experiments.structure.height_vocabulary "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" --full
PYTHONHASHSEED=1513 taskset -c 27 "${cpu[@]}" -m experiments.structure.height_vocabulary "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" --full --published
```

Revision `d76321b7`. The prefix and full SHA-256 receipts begin with `f63c960538df5248` and `b17e6326acb490d7`. The public tests in `tests/test_height_vocabulary_reports.py` check all denominators and subset relations.
