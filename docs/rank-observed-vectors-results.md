# S433. Median compression removes many feasible sewing programs

[Protocol](rank-observed-vectors.md) · [Implementation](../experiments/structure/rank_observed_vectors.py) · [Counts](../reports/rank_observed_scores.csv) · [Decision](../reports/rank_observed_gate.csv) · [Figure source](../paper/plot_rank_capacity.py)

We recovered the complete training vectors for each named bundle and ordered label. All label frequencies and coordinatewise medians matched the frozen model. For every label, the compact dictionary starts at its median and repeatedly adds an observed vector with the largest distance to its nearest retained vector, measured by the maximum absolute difference in log units. At most 15 entries are retained per label. The full dictionary adds every distinct observed vector to the median. There are 3,207 entries with medians alone, 13,933 in the compact dictionary and 42,616 in the full dictionary, summed over locations and labels.

![Image-only predictions and numerical support under reference selection](../paper/rank_capacity.svg)

The table uses **reference access throughout**. The test asks whether a single consistent correspondence supports the correct boundary, type, direction and numerical value on every stitch. It keeps the [S432](rank-command-capacity-results.md) mask space and the 3 mm rule. The evaluator can choose different entire training vectors for different panel pairs. No novel combination within a vector is added beyond the original median.

| Cohort | Median | Compact | Full | Correct direction, no amount test |
|---|---:|---:|---:|---:|
| All 500 | 129 | 181 | 269 | 307 |
| Unseen contours, 111 | 5 | 9 | 20 | 29 |
| Unseen panel graphs, 42 | 0 | 0 | 2 | 5 |
| Newly reachable boundaries, 124 | 45 | 65 | 100 | 119 |
| Count-assisted trials, 6 | 1 | 1 | 2 | 2 |

The full dictionary recovered 140 of 178 failures after direction was correct. The compact dictionary retained 52 of those 140 recoveries (37.1%), well below the 90% threshold. Its farthest-first rule spreads candidates across the observed range without considering how often requests occur or how long the receiving edge is. This result rules out this particular selection rule as a sufficient approximation. It does not bound the performance of every 15-entry dictionary.

The remaining 38 cases lack a simultaneous solution in the enlarged menu. A different correspondence or donor decision cannot rescue them within this menu because the check already searches both. The next discriminating comparison should hold the candidate budget fixed and use training receiver lengths to optimize the number of whole vectors within tolerance. Compare against the same farthest-first rule and full dictionary before fitting an image-only selector. Even perfect selection on this generated order would still miss 40 of 42 unfamiliar graphs with the full observed inventory.

## Reproduction

Use [S432](rank-command-capacity-results.md#reproduction), the training shapes and the original program labels. Cases where medians already succeed or no correct donor assignment exists are invariant to expansion. Those rows are carried forward. When the compact set passes, its witness also certifies the full set by inclusion.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.rank_observed_vectors "$ROOT" "$PAIRED" "$REFS" "$DATA" $f
done
python -B -m pytest -p no:cacheprovider -q tests/test_rank_observed_vectors.py tests/test_rank_observed_tables.py
python -B paper/plot_rank_capacity.py
```

Revision fbda0db5. Full receipt `b1055820ac990a6684ad05a3163290174cbf0be54969887083db1dbae674cd94`.
