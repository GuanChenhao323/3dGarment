# S85. Where the command reader runs out of feasible assemblies

[Protocol](bank-readout.md) · [Bounds](../reports/bank_capacity.csv) · [Exclusive categories](../reports/bank_capacity_attribution.csv) · [Paired changes](../reports/bank_capacity_pairs.csv)

We replayed the original image reader at all 408 known addresses on each of 500 inputs. Each address identifies a pair of named panel slots, a seam ordinal and a flip. All 483,144 emitted commands across the [S84](ring-cross-results.md) lists agreed with the archived predictions, including repeated appearances in different policies and ranks.

We then used the reference to look for any complete layout under the original local options. The search allows compatible panel renamings and cyclic shifts while preserving free edges, seam multiplicities and directions of traversal. Each success must reconstruct one entire design inside one bank. The union may choose a bank per design, never mix states across banks. Every successful witness is reassembled and tested by the independent cyclic checker.

For numerical recovery the predicted request must induce at most 3 mm of discrepancy when applied to the target receiver. The ease test uses the upper endpoint of its allowed interval. Changing an amount allows any value observed in training at that address and role plus the median. Changing a role allows a different training-supported operation and direction at that address with its corresponding median. The search may change the chosen layout under each condition. It does not adjust coordinates or test physical feasibility.

## First outputs and assembly ceilings

| Population | Any of nine first outputs, numerical | Any of their first four, numerical | Any exact contour | Correct kind | Correct direction | Correct amount with original reader |
|---|---:|---:|---:|---:|---:|---:|
| 500 designs | 80 | 87 | 362 | 238 | 221 | 106 |
| 111 unfamiliar contours | 1 | 1 | 46 | 15 | 14 | 3 |
| 42 unfamiliar graphs | 0 | 0 | 16 | 4 | 4 | 1 |

Every count allows choosing a single complete solution per image with reference access. On all designs, perfect assembly selection under the existing readout could add 26 numerical hits to the nine first-output union. On unfamiliar graphs it could add only one. No search was unresolved. The unsupported 26 unfamiliar graphs remain outside the three local banks even if all their commands could be corrected.

## What can additional command freedom recover?

| Population | Fixed | Only amounts flexible | Roles flexible with their medians | Roles and amounts flexible |
|---|---:|---:|---:|---:|
| All | 106 | 221 | 126 | 355 |
| Unfamiliar contours | 3 | 14 | 7 | 43 |
| Unfamiliar graphs | 1 | 4 | 3 | 16 |

On all designs, 138 lack a feasible contour. Of the other 362, 106 are already reachable, 115 require only numerical flexibility, 20 require a role change with its corresponding median, and 114 require both relaxations. Seven remain unreachable under both. No failed design can be restored by either single intervention independently. The 115 additional numerical opportunities correspond to 23.0 percentage points with a descriptive 95% interval of 17.34 to 28.62 over 325 reference groups. This measures a change in the feasible set. No predictor was given the target.

On the 16 reachable unfamiliar graphs, ten require both changes. Even when the boundary can be expressed, reranking alone is insufficient. We prioritize a joint role and amount reader with an amount-only control. A complete discrete program still requires a drawing, independent verification and downstream testing.

## Reproduction

Use the [S84 inputs and environment](ring-cross-results.md#reproduction). For a fresh run remove `--published` from the reader and then run the evaluator with `--first` followed by a run without flags. Replay the sealed predictions and grades with

```bash
"${cpu[@]}" "$s/bank_readout.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_bank_readout.py" "$ft" "$star" "$paired" "$refs" --published
```
