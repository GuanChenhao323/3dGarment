# The F1 deficit appears before matching individual edges

[Protocol](stitch-f1-loss.md) · [Mean loss by restriction](../reports/stitch_f1_loss.csv) · [Paired contributions](../reports/stitch_f1_terms.csv) · [Independent verifier](../experiments/structure/verify_stitch_f1_loss.py)

We scored the original [8B development outputs](paired8-results.md) with their actual panel assignments. In the 452 cases where both adapters produced a drawing, Program with Emitted trailed raw Geometry by **.01749** before requiring a match at the actual edge positions. Edge correspondence reduced that deficit by .00335. This partitions the difference between methods. For each method individually the actual edge test reduces the score.

| Contribution to Program Emitted minus Geometry raw | All 500 | Both accepted, 452 |
| --- | ---: | ---: |
| Rejection | −.01200 | 0 |
| Stitch count | −.00207 | −.00308 |
| Degree distribution | −.00156 | −.00137 |
| Panel assignment under the degree bound | −.00125 | −.00082 |
| Multiplicities between assigned panels | −.01319 | −.01223 |
| **Subtotal through panel pairs** | **−.03007** | **−.01749** |
| Individual edge correspondence | +.00625 | +.00335 |
| **Observed F1 difference** | **−.02382** | **−.01414** |

Numbers are rounded separately. The 452-design paired 95% intervals were [−.03247, −.00155] for the subtotal, [−.01077, +.01698] for individual edges and [−.03279, +.00521] overall. The multiplicity term alone included zero [−.02527, +.00103]. Requiring matching flip bits gave a subtotal of −.01979 and a final difference of −.01402 on these same inputs. Across all 500 the comparison to Geometry Procedure gave −.02401 through panel pairs and −.01618 overall with the original metric.

## What can projection change?

On 500 images the raw Program deficit against raw Geometry was .01700. Executing the emitted instructions on the Program drawings lowered F1 by another .00682 [−.01263, −.00119]. Even though the solver never changed a stitch address, the subtotal through panel pairs moved by −.00797 [−.01326, −.00316]. Only the geometric assignment can change that subtotal on a fixed stitch list. A different assignment also changes which individual edges compete. The [crossed check](paired8-panel-switch.md) measures both effects on the observed F1 before deciding whether to modify generation or matching.

## What the bound permits

For each unordered pair of assigned panels, match as many stitches as the lower of its two multiplicities. Each uses distinct edges on both sides. Orient each matched pair to respect the panel assignments and pair the endpoints, choosing either order for a self stitch. When testing flips, do this separately for each direction. No mapped edge is reused. This realizes the subtotal score if geometric costs and cyclic order are ignored. It does not recover a valid cutting pattern. Poor multiplicity agreement can arise from generated connectivity, a wrong geometric panel match, or both.

The independent check used a rectangular linear assignment to confirm the sorted degree bound. It replayed every endpoint witness against the original stitches for 474 Geometry and 468 Program outputs, two stages and two direction conventions, giving 3,768 checks. It also reproduced both tables.

## Replay

Use the [8B inputs](paired8-direction-results.md). For a fresh archive omit `--published` and use the resulting receipt in the second command.

```bash
args=("$val" "$addr" "$refs" "$star")
"${cpu[@]}" -m experiments.structure.stitch_f1_loss "${args[@]}" --published
"${cpu[@]}" -m experiments.structure.verify_stitch_f1_loss "${args[@]}" 0ddff9556eef64243d93bbc988bf20e9ee790a963e952241d2204507240c59d4 --public
```

Analysis 1847c37f. Independent check 099edd7b. Pilot dc07179fd2e3f21f4fdf96cfbb9952b42b0e5d1ba39c3033eee91a2826e843f1.
