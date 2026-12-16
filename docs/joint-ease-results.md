# Recovering ease on the Joint generator

## What explains the verification gap?

On the [frozen 500-image development set](joint-ease.md), 184 drawings had complete correspondence and 115 passed independent geometric verification. Of the latter, 60 also recovered all reference instructions and satisfied their own program. **The other 55 failed only on ease instructions.** The original reader cannot emit them. An equality can fit today’s allowance while failing to represent how much extra material the pattern allows.

We protected every predicted gather and retained the final coordinates. Each reader could only substitute directed ease for an equality. We checked the reference instruction and the 3 mm residual on the actual drawing separately. The number of matched seams was 10,158, including 763 reference ease seams. All policies recovered 279 gathers. No drawing was discarded.

| Permission source | Matched plain hits | Ease hits | Complete programs | Satisfy own rules | Joint successes | Joint on 111 unseen |
|---|---:|---:|---:|---:|---:|---:|
| Separate | 8,047 | 0 | 61 | 475 | 60 | 4 |
| Lookup | 7,994 | 369 | 88 | 476 | 85 | 4 |
| Lookup with 5% cap | 7,994 | 343 | 84 | 476 | 81 | 4 |
| Categorical | 7,994 | 439 | 94 | 475 | 91 | 7 |
| Interval | 7,995 | 436 | 94 | 475 | 91 | 7 |
| Length labels | 7,464 | 410 | 55 | 475 | 55 | 0 |
| Length labels, three counts matched | 7,798 | 346 | 66 | 475 | 65 | 0 |
| Length labels, ease count matched | 7,796 | 350 | 65 | 475 | 64 | 0 |

[Design and seam scores](../reports/joint_ease_scores.csv) · [Paired changes](../reports/joint_ease_pairs.csv). Hits require correct role, donor when applicable and at most 3 mm error on the reference receiver. The 5% condition tests amount while retaining Lookup's selected side. The counts in the last two control names refer to training frequencies. No subject-specific counts were supplied at inference.

## What did the program labels change?

Interval gained 30 and lost three joint successes against the prespecified ease-count control, a difference of +5.4 percentage points (design-paired 95% interval +3.2 to +7.8). The controls used the same architecture and training orders. Both read the same generated stream. All arms still share the program-trained gather predictions. This contrast isolates permission learning conditional on those decisions.

Among the 30 gains, 22 fixed errors only on true equalities, six only on true ease and two on both. The three losses were two on plain and one on ease. Across matched seams, the 285 extra hits split into 199 plain and 86 ease. Interval emitted 843 ease instructions and the matched-count control 827. Only 546 of the 843 matched a reference ease address, 476 also had the right donor and 436 passed the amount tolerance. A high predicted count alone cannot explain this result. [Transition types](../reports/joint_ease_drivers.csv).

Against Lookup, Interval gained six and lost zero joint successes. Five gains corrected only ease and one only plain. Categorical and Interval passed on exactly the same 91 designs. Categorical had three more ease hits. The evidence supports a difference in supervision and gives no evidence here for preferring the added endpoint loss. On the earlier 34 novel panel multigraphs there were still zero complete matches. The change from four to seven joint successes among unseen contours is conditional on only ten complete drawings.

## Sensitivity to repeated patterns

We repeated the comparisons after grouping designs by the reference signed cyclic graph, and after collapsing consecutive free edges. The [paired graph audit](../reports/joint_ease_cluster.csv) keeps all members of a sampled group together. Relative to the ease-count control, the exact grouping has 20 net-positive and one net-negative graph. Removing the best single graph leaves a net 23 extra successes. With merged free runs, 16 groups are positive and one negative. Removing the best leaves 21.

In a further [selection check](../reports/joint_ease_strongest.csv), each bootstrap draw reselects the highest joint total among the three length-derived controls, as does each leave-one-group-out calculation. Three-class matching gave the strongest overall control at 65. The net gap was 26 of 500. With 10,000 paired draws and seed 1212 the intervals were +3.00 to +7.40 points over designs, +2.55 to +8.18 over 325 exact groups and +2.14 to +9.13 over 267 collapsed groups. The smallest leave-one-group-out differences were 22 and 20 designs respectively. This sensitivity analysis conditions on the frozen models, prior development decisions and reuse of validation images.

## Scope and reproduction

Only the instructions changed. Verification, T2, panel IoU, pairing F1 and cutting stayed fixed. The [execution study](joint-ease-execution.md) separately restarts the solver from a common closed draft. Use the original Joint feature, training data, serial, plain and relation directories. The last three model paths are the full Interval, prevalence-control and ease-count fits from the [earlier training study](interval-program.md#reproduction). Use the conditional study directory as root and the same validation files.

```bash
cpu=(nice -n19 "$py" -B)
predict=(scripts/attach_joint_ease.py "$features" "$data" "$serial" "$plain" "$relations" "$trained" "$histogram" "$ease_count" "$root")
"${cpu[@]}" "${predict[@]}" --first
"${cpu[@]}" "${predict[@]}"
for name in audit_joint_ease cluster_joint_ease
do
  task=("scripts/$name.py" "$root" "$paired" "$refs")
  "${cpu[@]}" "${task[@]}" --first
  "${cpu[@]}" "${task[@]}"
  "${cpu[@]}" "${task[@]}" --published
done
```

Recreate the [figure](../paper/joint_ease.svg) from the aggregate CSV files with `python -B scripts/plot_joint_ease.py`. The script checks the geometry totals, the balance of paired changes and agreement with the execution totals before plotting.
