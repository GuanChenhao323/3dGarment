# S92. A separate budget for placing seams

[Protocol](split-assembly.md) · [All lists](../reports/split_assembly.csv) · [Paired changes](../reports/split_assembly_pairs.csv) · [Graph pool](../reports/split_assembly_pool.csv) · [Screen](../reports/split_assembly_gate.csv)

**Keeping four placements per graph recovered all 35 correct boundaries that Reserve lost while retaining a correct graph.** These are additional choices for a reference-assisted evaluator. The first prediction of Reserve stayed identical on every design. Of 36 historical losses, one had lost the graph itself and could not be recovered by changing edge positions.

## Same maximum number of outputs

A graph identifies which panels join and how often. A boundary specifies the cyclic arrangement of free and sewn edges with the correct pairings and flips, up to a consistent renaming and rotation. A complete numerical program also requires the correct seam operation, its direction and acceptable values on that layout. We count designs with at least one complete witness in each column. All methods use the same image-conditioned commands.

| Policy | Graphs / 500 | Boundaries | Direction | Numerical | Boundaries / 42 unfamiliar graphs | Numerical / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Flat 4 | 342 | 232 | 160 | 85 | 2 | 0 |
| Reserve 4×1 | 367 | 214 | 145 | 75 | 6 | 0 |
| Flat 16 | 369 | 304 | 201 | 104 | 5 | 0 |
| Joint 4×4 | 376 | 261 | 168 | 86 | 5 | 0 |
| Reserve 4×4 | 367 | 256 | 167 | 85 | 6 | 0 |
| Star 4×4 | 368 | 255 | 165 | 83 | 5 | 0 |
| Shift 4×4 | 8 | 4 | 2 | 1 | 0 | 0 |

Joint ranks graphs by the score of their best boundary. Reserve takes the diversity choices of [S91](graph-reserve-results.md). Star scores the neighbor multiset of each panel directly. Shift takes the Star graphs of another image while keeping placement and instruction scores tied to the original query. Flat spends its entire list on distinct named cyclic layouts. With four graphs and up to four placements each, Joint added ten exact layouts and lost 53 versus Flat 16. This is a change of −8.60 percentage points with a descriptive 95% group bootstrap interval of −12.85 to −4.89. All 86 numerical successes of Joint were already available to Flat 16. Among 111 unfamiliar boundaries, Flat 16 recovered 21 and Joint recovered 17.

Budget allocation can leave slots empty. Of 8,000 possible outputs, Flat returned all, Joint returned 7,604, Reserve 7,619 and Star 7,616. Respectively 0, 49, 48 and 45 of the 500 designs had fewer than 16 candidates. The three aligned split methods returned all 16 on each of the 42 unfamiliar graphs. There was no backfill. Compute was not matched.

## Direct graph prediction

On the **first prediction** Star had 322 correct graphs, 191 boundaries and 71 numerical programs versus 328, 188 and 75 for Joint. At four graphs Star added 11 and lost 19. At 32 it added three and lost 12, giving 429 versus 438. One Star search stopped after 31 graphs at the 20,000 node limit. Shift reused it. The unfamiliar subset had no such truncation. Star and Joint both reached 17 of 42 at 32, each uniquely recovering one. None of the split policies passed the screen. Before changing the scores again, measure which programs the original command reader could support under any feasible placement.

## Reproduction

Use the [S90 setup](regional-panels-results.md#reproduction) and sealed S91 predictions and grades. A fresh run omits `--published` on prediction and runs grading with `--first` and then without flags. Replay using

```bash
"${cpu[@]}" "$s/predict_split_assembly.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_split_assembly.py" "$ft" "$star" "$paired" "$refs" --published
```
