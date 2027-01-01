# S486–487. Matching a panel pair before retrieving the amounts

[S486 protocol](contact-shortlist.md) · [Code](../experiments/structure/contact_shortlist.py) · [Coverage](../reports/contact_shortlist_scores.csv) · [Pairs](../reports/contact_shortlist_pairs.csv)

[S487 protocol](address-factors.md) · [Code](../experiments/structure/address_factors.py) · [Coverage](../reports/address_factors_scores.csv) · [Pairs](../reports/address_factors_pairs.csv) · [Interaction](../reports/address_factors_interactions.csv)

We kept both image-conditioned Mix programs and changed only how we retrieved numerical vectors for the selected codes. Each policy first exhausts its preferred observations and then fills the remaining list with other observations of the same ordered code. Within each tier it follows the same image ranking. Every list has the same number of distinct physical vectors as Global at the same budget. Global replicated S485 on every case. Both Global and Address replicated S486 in the second study.

| Priority | Pair first | Pair eight | Pair 32 | Incident first | Incident eight | Incident 32 |
|---|---:|---:|---:|---:|---:|---:|
| Global | 112 | 136 | 170 | 113 | 139 | 173 |
| Anonymous contact | 111 | 140 | 171 | 112 | 143 | 172 |
| Anonymous contact with shifted image | 114 | 133 | 168 | 114 | 136 | 169 |
| Panel names | 113 | 146 | 170 | 114 | 148 | 171 |
| Edge positions and flags | 114 | 141 | 167 | 116 | 144 | 168 |
| Complete address | 114 | 144 | 174 | 116 | 147 | 175 |

The denominator is 500. First selects one vector per bundle. Eight and 32 allow the evaluator to choose from the respective prefixes using the target. A complete program needs one common signed sewn correspondence. No new geometry or projection is involved.

## What changes at eight

Pair with anonymous contact priority gained eight and lost four against Global (+0.80 percentage points, paired 95% interval −0.65 to +2.47). Against shifted images it gained eleven and lost four (+1.40 points, −0.21 to +3.28). Contact failed its primary screen. Complete address gained twelve and lost four against Global (+1.60 points, +0.19 to +3.25), motivating the second comparison.

Names alone gained eleven and lost one against Global (+2.00 points, +0.57 to +3.69). Position alone gained eight and lost three (+1.00 point, −0.41 to +2.54). Only Names passed the partial-key screen. The direct Names minus Position interval includes zero (+1.00 point, −0.59 to +2.64). Adding the names after matching on position changed coverage by only three designs, compared with ten without position. The interaction was −1.40 points (−3.04 to 0). All intervals resample 325 contour groups on this repeatedly used development set.

Among the 14 newly directed Pair cases, Global, Contact, Names, Position and Address covered 0, 3, 3, 2 and 3 at eight. All gave zero on the first choice within these 14. None recovered any of the 42 unfamiliar graphs even at 32. Since the clear partial-key gain requires the slot identities and does not improve the current single-output policy, we did not promote this result to a free-form method. The [whole-program conflict test](program-conflicts.md) instead asks how much numerical variation remains even with all identities and codes provided.

## Reproduction

Use the [S485 single-thread environment](incident-shortlist-results.md#reproduction) including the same feature paths. The helper runs the pilot, its replay, the full run and its replay. Case records stay on the server.

```bash
for mod in contact_shortlist address_factors; do
  run_stage "experiments.structure.$mod" "$ROOT" "$PAIRED" "$REFS" "$DATA" "$FT" "$TOWER" "$CELLS"
done
python -B -m pytest -q -p no:cacheprovider tests/test_contact_shortlist*.py tests/test_address_factors*.py
```

S486 protocol 2e651db6, code 4267fe30, aggregates 6cd0233a. Full receipt `c2e1b8cfec04a85855d7079c82b17ab2b38e5c3469b0200e56973981c2d5914a`.

S487 protocol 4ab5e5d6, code 5f362f5c, aggregates ec9a3dc4. Full receipt `127c0b06426a9dd3f40b6eda8f89644a469a0cac63ce969e28ef74f8e0208252`.
