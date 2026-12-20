# Most shortlists lack a compatible pair for at least one join

[Protocol](panel-library-compatibility.md) · [Exact minima](../reports/panelcompat_counts.csv) · [Decision](../reports/panelcompat_gate.csv)

For each seam form a matrix of directed residuals over the two candidate panels. A self-join uses the diagonal. The largest of the independent minima is a lower bound on the worst seam. For parallel seams between a pair take the elementwise maximum before minimizing. Finally choose a single candidate for each panel. A threshold is feasible if all selected pairs lie in the allowed matrix entries and all selected panels pass their self-joins. We remove unsupported values, branch on a remaining constrained domain, and skip candidates whose compatibilities are identical on every surviving neighbor. A finite search over distinct costs returns the minimum feasible threshold. We tested small cases by exhaustive enumeration and checked the assembled witness using the original curve evaluator.

| 42 novel plans | Individual seams possible on whole design | Also parallel groups | Also one choice per panel | Median optimal worst residual |
|---|---:|---:|---:|---:|
| Declared, top 32 | 4 | 3 | 0 | 42.03 mm |
| Declared, also allow original | 10 | 9 | 1 | 25.50 mm |
| Predicted, top 32 | 16 | 9 | 0 | 21.38 mm |
| Predicted, also allow original | 38 | 38 | 24 | 2.20 mm |

For the independent declarations and the extended set, 141 of 2,194 seams were impossible even with the best pair in isolation. That blocked 32 designs. One more failed once parallel seams had to agree, and eight more failed when all incident seams had to share panels. Allowing the predicted requests instead admits 24 designs. The original drawings alone already achieved one and 24 respectively. Success against a model's own requests can thus coexist with severe failure against the independently supplied commands. All these tests use the given addresses and omit cutting and geometric reassignment.

On the 42 matched familiar inputs the extended set admitted three designs under independent declarations versus 27 under predicted requests. We make no claim that novel structure alone caused the failure. The result rules out rescuing most of these drawings by reranking these fixed candidates alone. [Allow endpoint motion](panel-library-motion.md) to separate missing lengths from the effect of a continuous solve.

Run `experiments/structure/panel_compatibility.py ROOT PAIRED` after the [retrieval study](panel-library-results.md) with `--first`, then without it. Verify with `--published`. Revision b6ce028f, pilot 557504f7 and full 3773726d.
