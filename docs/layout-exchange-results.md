# S271. Same sewing layout, different drawing or instructions

[Protocol](layout-exchange.md) · [Replay](layout-exchange-replay.md) · [Outcomes](../reports/layout_exchange.csv) · [Paired changes](../reports/layout_exchange_pairs.csv) · [Intervals](../reports/layout_exchange_intervals.csv)

The image still helps place curves after fixing the predicted layout. Among 214 development images in 53 repeated layouts, replacing the drawing with another prediction of the same layout reduced mean panel IoU from .797 to .597. Joint success fell by 3.65 percentage points. Replacing only the instruction vector reduced joint success by 1.60 points, with a 95% interval spanning zero.

![Within-layout exchanges with paired intervals](../paper/layout_exchange.svg)

## Identical connections, fresh geometric matches

We used every ordered pair of distinct designs with identical Height action sequences. A partner must share the exact predicted sequence, including every sewn address and flip. The 1,034 exchanges yield 214 target averages. Each target contributes equally. Intervals resample whole layout groups, 10,000 times. All arms use the frozen projection with the same movement cap. We match each drawing anew to the recipient before evaluating its instructions and independently rematch the resulting projection. We recovered every original score on repeated layouts and found no rejected or failed generations or solves. A completed solve can leave requests unsatisfied.

| Replaced prediction | Complete match | All commands correct | Verified | Joint | T2 | Cut failures | IoU | F1 | Contour distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neither | 65.89% | 34.58% | 32.71% | 30.37% | 42.52% | 3.27% | .797 | .871 | 13.27 mm |
| Drawing | 54.81% | 32.40% | 29.03% | 26.72% | 38.33% | 3.04% | .597 | .781 | 39.78 mm |
| Instructions | 65.89% | 32.55% | 30.81% | 28.77% | 39.23% | 3.04% | .794 | .868 | 13.39 mm |
| Both from the same donor | 54.81% | 31.00% | 28.66% | 26.71% | 37.76% | 3.27% | .597 | .784 | 39.80 mm |

Using the target image for geometry gained 5.34 points of joint success and lost 1.69 on other exchanges. Its net effect was +3.65 [1.63, 5.71]. IoU improved by 19.93 points [16.38, 23.26]. This meets both criteria for retaining image-specific coordinates. There was a small increase in cutting failures, +0.23 points [0.00, 0.79]. Changing the drawing can change which edges match even with identical stitch indices. This explains why initial assignment and the command check can both change.

On the target drawing, using the target image for instructions gained 2.07 joint points and lost 0.47. Complete command recovery improved by 2.02 points [0.12, 3.90] and verified geometry improved by 1.90 [0.37, 3.65]. The joint difference of +1.60 [−0.23, 3.45] leaves the instruction criterion unresolved. On a donor drawing, the corresponding joint difference was only +0.02 points. The difference of these effects was +1.59 [0.48, 3.00]. This interaction is compatible with the two predictions working better together on the original design. It cannot establish that explicit instructions outperform a trained layout lookup. [S268](crossed-readers-results.md) addresses that comparison directly.

## Limits of the exchange

Only 374 of the 1,034 replacements changed an instruction. In the 128 targets belonging to groups with varying instructions, original joint success was 7.81% and replacing instructions yielded 5.13%. A target in this subset can still have some donors with identical predictions. Keeping 286 singletons unchanged, joint success over all 500 was 15.60% originally, 14.04% with replaced geometry, 14.91% with replaced instructions and 14.03% with both replaced.

Only five of the 111 unfamiliar contours and one of the 42 new graphs had an eligible donor. No arm achieved a joint pass on either subset. This study gives little information about generalization to unfamiliar styles. It supports preserving image-dependent geometry and testing the interaction with predicted commands during generation. It gives no reason to replace all drawings by one per layout.
