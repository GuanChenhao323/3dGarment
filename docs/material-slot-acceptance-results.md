# Turning off a predicted value does not fix all binding errors

[Protocol](material-slot-acceptance.md) · [Counts](../reports/slotaccept_counts.csv) · [Paired changes](../reports/slotaccept_pairs.csv) · [Transitions](../reports/slotaccept_events.csv) · [Decision](../reports/slotaccept_gate.csv)

We froze the roles and slot assignments from [Adaptive](learn-material-values-results.md). Each assigned group could accept the predicted amount or keep an existing command with the same role. The training-only shadow predictions gave 2,913 slot decisions, including 133 groups in which the replacement corrected every instruction after at least one original error, and 71 losses in the opposite direction. The alternative per-stitch fit had 548 gains and 448 losses on 9,989 training decisions. Both fits used ridge regression on predicted agreement and group composition.

| Method or bound | Full programs / 500 | New numerical opportunities recovered / 11 |
|---|---:|---:|
| Keep every compatible default at Adaptive roles | 113 | 0 |
| Adaptive | 115 | 5 |
| Learned Group | 116 | 5 |
| Learned Stitch | 116 | 4 |
| Reference chooses by group | 119 | 6 |
| Reference chooses by stitch | 119 | 6 |
| Reference reallocates both original offers and both values at Adaptive roles | 126 | 11 |

Group accepted 531 of 689 slot decisions, Stitch accepted 1,414 of 2,070 individual decisions. Group kept all five Adaptive wins over Select, repaired one of five losses and made no further whole-program changes compared with Adaptive. The paired difference against Adaptive was +0.2 percentage points with a grouped 95% interval from 0 to +0.67. Group tied Frequency with three wins and three losses. No new unfamiliar design was recovered. The planned projection threshold failed.

At most four of 11 recoverable numerical failures can be fixed by declining a proposed edit with this default. The other seven require a wider choice of locations, a different original command at the same role, or both. We [separate these alternatives and learn a placement rule](material-slot-placement.md).

## Replay

Revision 232fcf28. Run `python -B experiments/structure/accept_material_slots.py "$star" "$paired" execute`, then replace `execute` with `grade --refs "$refs"`. For each stage apply `--first`, then omit it, then verify with `--published`. Prediction and grading receipts begin 8a912e58 and 6d0e9e2f. The event labelled new can overlap gained. Gained, lost and other partition the cohort.
