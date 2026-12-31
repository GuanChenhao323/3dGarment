# S432. A correct boundary does not guarantee a compatible program

[Protocol](rank-command-capacity.md) · [Implementation](../experiments/structure/rank_command_capacity.py) · [Levels](../reports/rank_command_scores.csv) · [Transitions](../reports/rank_command_changes.csv) · [Newly reachable cases](../reports/rank_command_decision.csv)

Among the 124 additional exact boundaries available in [S431](rank-mask-energy-results.md), 121 supported every type, 119 also supported the right direction and only 45 supported every numerical request. Even these 45 require reference selection. We therefore tested whether compressing each ordered instruction vector to a single median was responsible for the remaining failures.

For each connected component, we enumerate compatible cyclic correspondences of sewn edges. Each correspondence determines how many free edges must follow every sewn edge to obtain an exact contour. We filter the panel domains accordingly. For every compatible pair of masks, we grade each available vector by its weakest instruction under this same correspondence. We search descending thresholds, enforcing all pair constraints jointly and assigning connected components one to one. Recompiling the chosen vectors and masks must reproduce the attained level under independent correspondence scoring. The final test applies a 3 mm tolerance at the reference receiver length.

| 500 development designs | Structure | Also type | Also donor | Also amount |
|---|---:|---:|---:|---:|
| Height, signed order only | 323 | 211 | 201 | 119 |
| Best fixed-address vectors, signed order | 323 | 317 | 309 | 131 |
| Height, exact contour | 195 | 134 | 129 | 78 |
| Best fixed-address vectors, exact contour | 195 | 192 | 188 | 84 |
| Best legal addresses and vectors, exact contour | 319 | 313 | 307 | 129 |

Only the two Height rows score emitted predictions. The other rows use the reference to select the best combination of whole vectors from training. The exact test allows consistent renaming and cyclic shifts, which explains why it can differ from the named rule score. Tightening the signed-only vector test to require an exact boundary while allowing address changes gains one full program and loses three. The two totals conceal that tradeoff.

On 42 unfamiliar panel graphs six legal exact boundaries exist. Five support the correct directions, none the complete numerical program. On the six separate S430 count-assisted trials, both legal exact boundaries support the correct directions and one supports the numerical program. We retain all other failures in each denominator.

## Reproduction

Use the completed [S431](rank-mask-energy-results.md#reproduction) archives with the original training bank. Run the checks on CPU with the research environment.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.rank_command_capacity "$ROOT" "$PAIRED" "$REFS" $f
done
python -B -m pytest -q -p no:cacheprovider tests/test_rank_command_capacity.py tests/test_rank_command_tables.py
```

Revision 150dbf87. Full receipt `15eadcf57c6f3a13d9c47bcb93ad2d954967e76c10c7cd1ee5b8d9e0ce27ecbb`.
