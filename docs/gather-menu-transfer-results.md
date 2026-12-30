# S365. Correcting the requested amount on actual drawings

[Protocol](gather-menu-transfer.md) · [Counts](../reports/gather_menu_scores.csv) · [Transitions](../reports/gather_menu_changes.csv) · [Decision](../reports/gather_menu_gate.csv) · [Implementation](../experiments/structure/gather_menu_transfer.py)

We returned to the [S329 Aligned reader](boundary-to-geometry-results.md). On each raw drawing, the original evaluator matches panels by contour and edges by position before transferring the reference commands. We checked that the complete mapping, number of correct requests and complete program flag agreed with Aligned on every design. The two interventions consult the reference. They measure what an improvement in gather selection might buy under this specific drawing model and projection.

## Which drawings were eligible?

Of the 500 drawings, 309 had incomplete geometric matches. Of the other 191, 103 had a correct program, 49 failed at least one instruction that the intervention could not change, and 16 had no common acceptable menu index for at least one variable gather group. The remaining 23 could be corrected. Every other drawing kept its original Aligned solution.

For the 23, Near changes each failing gather group to an acceptable log scale closest to its training median. Center minimizes the largest request error within each such group, in mm at the reference receiver. The policies chose different commands on 17 designs, giving 40 fresh projections after deduplication. We fixed panel geometry before projection, addresses, donor, family and the original 10 mm movement budget. All projections returned valid results. We retained every failed geometric or command check.

| 500 designs | All instructions | Satisfy own instructions | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned |103|145|115|87|82|75|.744822|.769722|16.576|
| Near |126|143|120|92|87|75|.744918|.769722|16.572|
| Center |126|143|120|92|87|75|.744912|.769722|16.571|

Both interventions gained the same five joint passes and lost none. Because the intervention targeted failed programs, it protected every original joint success by construction. Among the 23 changes, the original commands were satisfied on seven drawings. Each corrected set of commands was satisfied on five. Those five also met the independent geometry check. Eighteen missed their own corrected requests, even though the requests themselves agreed with the reference at 3 mm. This isolates the difference between predicting a correct requirement and executing it. Neither intervention affected the 111 unfamiliar contours or the 42 unfamiliar multigraphs.

## Relating signed order to geometric transfer

The [S364 subset](scale-exchange-results.md) was selected under Joint's numerical outputs and signed cyclic matching. We use it only to stratify the Aligned interventions. Of its 78 feasible misses, 36 had complete geometric pairing. Of the 68 that permitted gather-only changes in that test, 26 retained complete pairing. Aligned already had three full programs on those 68. It acquired nineteen more, yet joint passes rose from three to seven. The other four numerical corrections and one additional joint pass came from outside the 78.

All three registered screens failed. We [check the panel and movement restrictions](gather-motion-screen.md) before considering another scale predictor.

## Reproduction

Use the [S364 setup](scale-exchange-results.md#reproduction) with the [S329 drawing and evaluation archives](boundary-to-geometry-results.md#reproduction) available. Use a fresh private output directory within the study root. Run from the research repository with the scripts directory on PYTHONPATH and one CPU thread.

```bash
check=("$star" "$paired" "$refs" "$data")
stages gather_menu_transfer "${check[@]}"
run verify_gather_menu_transfer "${check[@]}" "$(receipt gather_menu_transfer)"
python -B scripts/plot_gather_transfer.py --check
python -B -m pytest -p no:cacheprovider -q tests/test_gather_menu*.py
```

For a complete recomputation, use `run gather_menu_transfer "${check[@]}" --full --published`. The faster verifier checks all case and source receipts, controls, recomputed tables and the projection status on changed cases. It also repeats the pilot and the first, middle and last cases of the changed, differing and gather subsets, removing duplicates.

The pilot and full receipts start d8c498d4 and ad0585cc. The pilot replay matched. The verifier checked all 500 records and three tables and reran twelve cases from their sources.
