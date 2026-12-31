# S431. Link weights recover two more exact boundaries

[Protocol](rank-mask-energy.md) · [Generator](../experiments/structure/rank_mask_energy.py) · [Scorer](../experiments/structure/grade_rank_mask_energy.py) · [Scores](../reports/rank_mask_scores.csv) · [Pairs](../reports/rank_mask_pairs.csv) · [Intervals](../reports/rank_mask_intervals.csv) · [Decision](../reports/rank_mask_gate.csv)

All 500 Height proposals retained their own panel sets, partners, cyclic sewing order and flips. The unit-weight check recovered the original objective value in every case. We transported both ends of each stitch by sewn ordinal and required a training-supported bundle at each pair of named slots. A panel could change its number of free edges and where they occur. We maximized the score jointly over all such mask choices by eliminating one variable at a time. At traceback each assignment had to recompile through the original decoder. The three new conditions share the same trained weights and legal assignments.

| Image-only planner | Actions changed | Command sequences changed | Interval presence | Exact boundary | Complete named addresses | Complete named rules |
|---|---:|---:|---:|---:|---:|---:|
| Height | 0 | 0 | 320 | 195 | 155 | 77 |
| Mask | 80 | 41 | 316 | 189 | 151 | 77 |
| Balanced | 29 | 10 | 320 | 197 | 158 | 78 |
| Peak | 31 | 11 | 320 | 197 | 158 | 78 |

Balanced reduces the contribution of each connection according to the number of connections incident to its panels. Relative to Height it gained two exact boundaries and lost none, a change of +0.40 percentage points with a paired 95% interval of 0.00 to +1.04 over 325 contour clusters. Neither gain occurred among the 111 unfamiliar contours. On 42 unfamiliar panel multigraphs all arms retained six signed orders, four exact boundaries and zero complete named rules. The registered minimum was five net gains overall. We stopped before drawing.

In secondary comparisons, using the highest-scoring complete command vector during optimization (Peak) gave no paired changes on any of the four scored endpoints relative to marginalizing commands (Balanced). Keeping legality while removing all connection scores (Mask) lost nine exact boundaries and gained three relative to Height. These results offer little reason to change the decoder solely to sharpen the operation scores.

## What the legal assignments could contain

[Reference-assisted limits](../reports/rank_mask_limits.csv) use a single cyclic map per component and a one-to-one assignment of components. The numerical program is checked separately in [S432](rank-command-capacity-results.md). Exact topology here has no coordinate tolerance. It records every subdivision. Interval presence collapses a nonempty free run to a single edge.

| Source | Signed | Interval presence | Exact | Same-degree masks available | Also legal bundles |
|---|---:|---:|---:|---:|---:|
| Height, 500 | 323 | 320 | 195 | 321 | 319 |
| Unseen contours, 111 | 32 | 31 | 9 | 32 | 31 |
| Unseen graphs, 42 | 6 | 6 | 4 | 6 | 6 |
| S430 reference-selected, 6 | 3 | 3 | 0 | 3 | 2 |

Of 128 signed hits with wrong boundaries, 125 retained the locations of the free runs under some correspondence. Of 124 additional reachable boundaries, 40 required changing only one panel and 84 required several. We recovered a witness for every positive support result and checked its canonical contour. In the separate six reference-assisted trials, both reachable corrections required multiple panels. The third signed hit admits suitable masks in isolation but lacks a simultaneous assignment of their connection bundles. No result from this row counts toward image-only performance.

## Reproduction

Use the inputs from [the count study](band-degree-totals-results.md), including the corrected shortlist. Run each first-eight pilot, replay it, run the inclusive full set and replay. Use only the published flags when checking existing archives.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.rank_mask_energy "${inputs[@]}" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_rank_mask_energy "$ROOT" "$PAIRED" "$REFS" $f
done
python -B -m pytest -q -p no:cacheprovider tests/test_rank_mask_energy.py tests/test_grade_rank_mask_energy.py tests/test_rank_mask_tables.py
```

The prediction revision was 32cd2400 and the corrected grading revision was 2aefa70d. Full receipts were `f1785d913ee2fc65615719ac13d6d6683bcfde97d0240350602c13bbcc85bd46` and `00d39f80d1c2cd3e92ed6349622351e68c73c95769bfe25b8b860c243a6d6138`.
