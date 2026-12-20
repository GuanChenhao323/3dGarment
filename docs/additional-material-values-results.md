# A single garment-wide parameter cannot repair most missing amounts

[Protocol](additional-material-values.md) · [Minimum counts](../reports/materialvalues_counts.csv) · [Decision](../reports/materialvalues_gate.csv)

Of 500 first proposals, 301 had a compatible signed order. Choosing a complete command per seam from Ordinal or Port Whole with the reference available gave correct types and donors on 201. Of those, 118 could also recover the numbers. We asked how many additional typed scalars would suffice for the remaining 83 designs if a reference could assign each new value to any subset of seams with an already available correct role.

| Subset | Direction possible | Already full | One more value | Two | At least three | Maximum needed |
|---|---:|---:|---:|---:|---:|---:|
| All 500 | 201 | 118 | 28 | 43 | 12 | 7 |
| Unfamiliar contours, 111 | 9 | 3 | 1 | 4 | 1 | 5 |
| Novel graphs, 42 | 0 | 0 | 0 | 0 | 0 | — |
| Newly correct direction with Port, 26 | 26 | 3 | 12 | 10 | 1 | 3 |

Only 28 of 83 could be recovered with one more scalar per design. Of those, 20 could use a gather multiplier and eight an ease cap. The best single typed constant across designs covered only four. A different pair of values on each garment could cover 71 of the 83. This is a capacity estimate. The oracle chooses a signed mapping, the offer at each seam and which seams receive new values. There is no evidence here that these decisions are available to a predictor, that compatible intervals identify a common physical variable or that projected drawings would pass verification.

## Calculation

For each admissible component match we retained the target seams with a correct role but no correct numerical offer. We discarded any map missing a required role. At a common assignment state, any strict superset of another requirement set can be discarded because additional intervals cannot reduce the minimum. For each remaining assignment we selected the smallest right endpoint and removed all intervals covering it, separately for each operation type. Each newly selected interval is disjoint from all previously selected ones of that type. The count both suffices and lower-bounds the number required. For a single constant, the first point of any nonempty common intersection is a lower endpoint. The search counts designs once across alternative mappings.

Run `python -B experiments/structure/additional_material_values.py "$star" "$paired" "$refs"` after the [selection study](cross-draft-choice-results.md), with `--first`, without it and with `--published`. Revision 932e92b9. Receipts d1b13f41 and c90ebab5.
