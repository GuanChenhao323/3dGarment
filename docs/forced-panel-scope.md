# Where could inserting one group suffice?

This [companion analysis](forced-panel-groups.md) uses only completed [S335](graph-proposal-votes-results.md) and [S450](repeated-presence-results.md) records. It fixes a diagnostic partition before the S451 solvers finish. No new solving outcome enters this table.

## Candidate coverage before solving

For each image, check whether any of the five S335 plans matches the reference panel multigraph, including parallel edges and self seams and allowing panels to be renamed. On the failures, compare Height's **named** panel inventory with the reference. Use the first three wholly absent groups ranked by the mean panel score from the actual image. Count each design once.

| Designs missed by all five | Total | Exact inventory | No group wholly missing, inventory wrong | All missed groups below rank three | Other omissions remain | Extra panels to remove | One insertion suffices |
|---|---:|---:|---:|---:|---:|---:|---:|
| All development | 116 | 48 | 24 | 1 | 13 | 7 | 23 |
| Unfamiliar contours | 59 | 21 | 11 | 1 | 8 | 5 | 13 |
| Unfamiliar multigraphs | 30 | 13 | 5 | 0 | 3 | 1 | 8 |
| Common count misses in the five-reader failures | 26 | 9 | 5 | 0 | 3 | 1 | 8 |

[Full partition](../reports/forced_panel_scope.csv). Rows overlap. The last three columns contain at least one correctly proposed group. If choosing just one such group leaves missing panels, we count that first, even if extra panels are also present. Otherwise we check for extras. The last column means the union of the selected group and the baseline set is exactly the named target. Re-solving can change other slots, so this is neither a forecast nor an upper bound on graph recovery.

Of the 42 unfamiliar graphs, Height matched eight, and another four appeared among the other four S335 predictions. Of the remaining 30, **12** had a true group in the first three, nine in first place. Eight could recover the named inventory by adding one proposed group and changing nothing else. All eight also belonged to the [26 cases](degree-selection-results.md) where a separate pool of seven related predictors never got the stitch count right. Thirteen of the 30 already had the exact named inventory. For those, adding a missing name cannot be the explanation for graph recovery. Any success would need a different connection or a renaming.

In [CAD consensus selection](https://arxiv.org/html/2608.09706v1), agreement among compiled candidates and the best available candidate answer different questions. S335 already tried voting on our generated multigraphs. The new diagnostic asks whether any correct alternatives lie **outside** that pool before investing in selection. S335 and the seven-reader pool overlap and have different membership. We do not interpret their results as equal-cost comparisons.

## Reproduction

Use the same environment and ROOT as [S450](repeated-presence-results.md#reproduction). Run on the server.

```bash
python -B -m experiments.structure.cross_forced_panel_groups "$ROOT"
python -B -m experiments.structure.cross_forced_panel_groups "$ROOT" --full --published
python -B -m pytest -q -p no:cacheprovider tests/test_cross_forced_panel_groups.py tests/test_forced_panel_scope.py
```

The script checks the S335 grade receipt `98fac4fdbe82a81b4e94cf353f76c217b03bbc7db4d1aa2d51156e74c7242f45`, the S450 receipts, the paired list, independent references and each Height input. The `exact` column here means identical named inventories. In contour tables that word denotes full discrete contour recovery. The optional `--receipt` takes the separate S451 grade receipt for the after-solve overlap check.
