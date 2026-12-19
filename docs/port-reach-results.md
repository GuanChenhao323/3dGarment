# The graph search omits useful alternatives and the readers miss their instructions

[Audit plan](port-reach.md) · [Enumeration](../scripts/audit_balanced_reach.py) · [All counts](../reports/portreach_scores.csv)

On 42 novel development graphs we allowed reference selection over three planners. The 64 retrieved neighbors per input and the structural models were unchanged. We checked whether **one candidate and one common correspondence** could satisfy all conditions for each measure. Different measures can have different witnesses. All stages include the original plans. The proposal count sums over designs and planners, so repeated designs and equivalent graphs can occur.

| Allowed candidates | Proposals | Both counts | Panel graph | Oriented order | Signed contour | Emitted roles | Emitted complete | Feasible with reference vectors and amounts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 126 | 11 | 10 | 8 | 4 | 1 | 0 | 5 |
| Four per planner | 504 | 18 | 14 | 11 | 6 | 2 | 0 | 8 |
| All single switches | 9,307 | 29 | 17 | 16 | 9 | 2 | 0 | 13 |
| Also two disjoint switches | 100,508 | 37 | 23 | 20 | 12 | 4 | 0 | 17 |

The last column allows the independent checker to select a whole training vector per generated structural option and choose its continuous value within its training range. It retains order and flips and ignores free edge subdivisions. Under the largest search, changing amounts on the original roles alone admitted four designs. Reselecting vectors at the training median alone admitted one. The full diagnostic admits 17, **without any guarantee that coordinates can realize the program**. Even the 37 count-compatible designs lose 14 to panel incidence and another three to cyclic order or flips.

Removing the four-plan cutoff added five feasible programs. Adding disjoint pairs added four more at over ten times the single-switch proposal count. Only the first change crossed the registered threshold. No original reader recovered a complete ordered program on any of these images. Before scaling search, [evaluate existing image readers](port-readers.md) on the same addresses. All results use the same development designs. The final row is an opportunity bound for the specified search.

Use the [proposal archive](port-components-results.md), [axis study](typed-capacity-results.md#replay) and Typed variables. Run `twice scripts/audit_balanced_reach.py "${d[@]}" "$paired" "$star" "$refs"` or a single full invocation with `--published` for replay. Pilot and full receipts begin afcc1173 and 782ba7a3.
