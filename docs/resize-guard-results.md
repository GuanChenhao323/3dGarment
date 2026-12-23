# Guarding existing length differences changes the equality baseline

[Comparison plan](resize-guard.md) · [Results](../reports/resize_guard.csv) · [Paired changes](../reports/resize_guard_pairs.csv) · [Per-attempt overlap](../reports/resize_guard_overlap.csv)

All rows concern the same 888 panel edits on 58 of 500 raw Program drawings that verified before any projection. The other 442 drawings are unavailable. The original test keeps one whole panel fixed and allows at most 10 mm L1 per vertex on its neighbors. Twenty edits had zero span. We keep those failures. Passing requires the edit, clean cuts and every directed reference request on the original addresses. All results are conditional on the selected raw parents.

| Response | Passes | Mean pass rate across parents | Mean unpinned movement per edit in mm |
|---|---:|---:|---:|
| Hold | 225 | 27.55% | 0 |
| Unconditional equality | 451 | 53.70% | 23.390 |
| Guarded equality | 728 | 80.42% | 11.214 |
| Lookup | 705 | 77.16% | 9.219 |
| Lookup with emitted values on shared roles | 708 | 77.37% | 9.242 |
| Lookup with emitted commands on different roles | 715 | 79.09% | 9.285 |
| Emitted | 718 | 79.31% | 9.308 |
| Emitted with ease replaced by guarded equality | 728 | 80.42% | 10.785 |
| Independent declarations, diagnostic | 753 | 82.54% | 9.325 |

Mean movement sums absolute changes across all other vertices and averages within a parent, then across parents, including failed responses. The sum can exceed the per-vertex limit. The [paired results](../reports/resize_guard_pairs.csv) also give differences on attempts successful for both methods in micrometres. The column reused counts parents for which a new policy matched a previous one, allowing direct reuse of its scores.

## Which seams should be equalized?

Unconditional equality asks the solver to remove the entire discrepancy on every seam up to the 3 mm tolerance, even when this conflicts with the construction. Guarded equality instead preserves the measured ratio on the 86 of 744 seams already beyond that tolerance. It gains 302 successes and loses 25. The difference in mean parent rates is +26.72 points with a 95% bootstrap interval of [+1.69,+56.47] when resampling the 19 named stitch graphs. Much of the apparent advantage of a full program over unconditional equality is available from this geometry-only check.

The complete emitted instructions win 20 and lose 30 against guarded equality. On 698 common successes the emitted instructions save 2.404 mm per edit on average, graph interval [1.257,3.902]. Removing only the emitted ease permissions and applying guarded equality there yields exactly the same pass flags as guarded equality throughout. It still leaves gather commands in force, and reduces average motion on joint successes by 0.457 mm relative to the geometry-only guard. The same pass count need not mean the same drawing.

## What came from the model?

Relative to Lookup, Emitted gains 15 and loses two. Replacing whole commands on discrepancies in kind or donor gives 12 gains and two losses across six parents in six graphs. These switches can also change the number, so the ten net gains do not identify a pure type effect. Replacing just the value where both sources agree about kind and donor adds three successes on **one parent**. Each individual pass change was the same regardless of which exchange happened first. Excluding any single named graph leaves 10 to 13 net gains for Emitted compared with Lookup. These exploratory results concern downstream edits after successful generation. They do not establish a general advantage in image-to-pattern generation.

## Independent diagnostic

After sealing, the same solver with the original independent requests passed 753 edits. Of the 135 failures, 20 had zero span, 114 left a residual outside tolerance and one failed cutting alone. Each successful Emitted or Guarded Equal response was on an edit that passed this diagnostic as well. An evaluator that could choose the right one after grading would get 748, leaving five other diagnostic successes. A real selector would need to distinguish the 50 disagreements without access to the reference. S112 tested only fixed responses. The [subsequent two-response study](resize-choice-results.md) reached this union without referring to per-edit scores. The local diagnostic cannot certify infeasibility.

## Reproduction

Use the [same paths](pinned-resize-results.md#reproduction) and [four parent archives](resize-parents-results.md). Run the commands without the publication flag on a fresh study. The final audit rebuilds the overlap table from the sealed per-edit results and uses no raw identities in its output.

```bash
taskset -c 27 "$py" -B "$s/predict_resize_guard.py" "$star" "$Validation" "$draw" --published
taskset -c 27 "$py" -B "$s/grade_resize_guard.py" "${args[@]}" --published
taskset -c 27 "$py" -B "$s/audit_resize_guard.py" "$star" --published
```
