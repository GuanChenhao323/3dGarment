# Which panel mistakes can pairwise supervision see?

[Diagnostic plan](panel-swap-test.md) · [Counts and strata](../reports/panel_swaps_scores.csv)

The original Joint plan and Free head had 103 incomplete designs where even the cheapest incidence-preserving panel assignment cost more than the unrestricted optimum. The geometry matcher and the chosen incidence witness differ at 430 panel positions across 178 nontrivial cycles. In 45 designs more than one cycle changes, and in 36 at least one cycle involves three or more panels. These counts overlap. Fifteen designs also need positive excess at the edge level under that witness.

| Successive conditions on the saved witness | All panel discrepancies | Unseen target contours |
|---|---:|---:|
| Positive panel excess | 103 | 26 |
| Only one pair exchanges assigned partners | 44 | 9 |
| Also permits complete stitching at minimum edge cost | 36 | 5 |
| Also selected as a training-style nearest neighbor | 30 | 4 |
| Also favors the incorrect swap under squared support distance | 10 | 1 |

The choice of neighbors explains only part of the shortfall. Removing the neighbor condition from the last row leaves twelve cases overall. These results apply to the saved witness. Another permutation could require fewer changes. Actual edge tie resolution could also miss a feasible full correspondence.

Of 184 originally complete designs, both Individual and Relative retained 178 each, including 177 in common. Of 103 panel discrepancies, Individual recovered nine and Relative ten, including six in common. Individual also recovered the one tied case, and Relative recovered one of 28 edge discrepancies. Neither head recovered any of the 184 incorrect panel multigraphs. These counts reproduce the initial totals of 188 and 189.

Only ten meet the threshold conditions, below the 52 required for a direct neighbor ranking experiment. We will skip that fit. The next diagnostic should test whether sampling curves and retaining concavities captures disagreement across complete permutations. The results do not justify attributing all mismatches to swapped neighbors or treating the privileged assignment as a model output.

## Reproduction

Use the private root from [outline training](relative-outline-results.md) after the [assignment archive](edge-assignment-results.md) and initial grading have sealed. The original Joint drawing is reloaded for each panel discrepancy. The panel costs are recomputed and checked against the original excess.

```bash
nice -n18 "$py" -B scripts/check_panel_swaps.py "$paired" "$refs" "$root" --first
nice -n18 "$py" -B scripts/check_panel_swaps.py "$paired" "$refs" "$root"
cmp "$root/panel_swaps/all/scores.csv" reports/panel_swaps_scores.csv
PYTHONPATH="scripts:." "$py" -B -m pytest -q -p no:cacheprovider tests/test_panel_swaps.py tests/test_panel_swap_tables.py
```
