# Completing the seam list recovers none of the 36 missed novel graphs

We retained the original **42 development targets with a panel multigraph absent from the training archive**. The regenerated sewing instructions add 22 seams on five of them. The same six predictions match incidence before and after the addition. No missed graph becomes correct. Two of the four exact signed contour matches disappear when using regenerated reversals on the shared pairs. Membership in this group is defined by the original archive throughout. It does not establish component-library novelty.

In this [post hoc comparison](replay-sewn-inventory.md), each of the 500 images has one fixed predicted structure shared by all seven drawings. We first replace reference directions on the common addresses, then insert the remaining right_wrong records on the same panel boundaries. Parentheses give losses and gains relative to the column immediately to the left. These are paired counts of designs.

| Structure required | Archive | Common with replay directions | Full replay inventory |
|---|---:|---:|---:|
| Panel and seam counts | 325 | 325 (0, 0) | 310 (15, 0) |
| Panel multigraph | 316 | 316 (0, 0) | 309 (7, 0) |
| Cyclic sewn order | 314 | 314 (0, 0) | 307 (7, 0) |
| Also reversal | 301 | 255 (47, 1) | 252 (3, 0) |
| Also unsewn runs | 298 | 252 (47, 1) | 249 (3, 0) |
| Also subdivision | 177 | 154 (24, 1) | 152 (2, 0) |

All 34 designs with additional seams fail at the counts stage under the expanded inventory. The direction effect persists among the 371 close reconstructions. Their signed order count changes from 256 to 239 on the common addresses, then to 236 including extra records. In the 129 with larger vertex drift, signed order changes from 45 to 16, then stays at 16. A pooled result would hide the concentration of losses in the latter group.

## What survives on the original geometric assignment?

Among the 94 [simultaneous successes](contour-menu-results.md) of the vote, 91 contain no reversal disagreement against the archive. Under replay this becomes 90, losing two and gaining one. No extra seam occurs there. For exact signed contour isomorphism on this subset the total stays at 61, with one loss and one gain. Isomorphism can choose a different matching. Neither check re-estimates the operation on an additional edge or measures drape.

**Decision.** Keep graph coverage as a separate modeling problem. Changing the evaluation convention alone did not recover a single failed panel graph. This does not measure how the model would learn from revised training data. [Reinstantiation](native-flip-results.md) is a proxy. Compare against stored source records when available before any relabeling. Keep the frozen study unchanged.

[Paired transitions](../reports/replay_sewn_inventory.csv) · [Code](../scripts/replay_sewn_inventory.py). Use the same private paths as the native replay. The first stage rechecks 16 designs. It covers no added seams, so synthetic tests exercise insertion and address conflicts and the full run checks all 34 affected designs against their archived file hashes.

```bash
for flag in --first "" --published; do
    python -B scripts/replay_sewn_inventory.py "$star" "$paired" "$refs" $flag
done
```
