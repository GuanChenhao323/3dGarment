# Available operation types at the generated joins

[Protocol](panel-kind-errors.md) · [Audit](../scripts/audit_panel_kind_errors.py) · [Support](../reports/panelkind_scores.csv) · [Confusions](../reports/panelkind_pairs.csv)

**For 205 of 218 type failures, the existing bank admitted the correct types on the generated stitches.** This is per panel, under the fixed geometric mapping and selected structure. Every incident panel pair must use one whole label vector. We used reference types to test availability only. Two feasible panel repairs need not be compatible with each other. This check ignores amount and donor.

On the 111 unfamiliar contours the three runs supplied 521 stable matches involving ease or gathering. Thirteen of the 218 misses were impossible even with per-slot choices. Each included a wrong instruction where the original named pair was absent from the reference. Across 3,444 incident stitch observations, 2,139 named pairs matched the geometric reference, 75 named a different reference stitch, and 1,230 had no named counterpart. An ordinary stitch can appear twice when both adjacent panels are evaluated. Each self join is counted once per panel.

| Intended operation | Predicted operation | Panels with this error | Only this confusion | Feasible | Mode corrects | Interval corrects |
|---|---|---:|---:|---:|---:|---:|
| Gather | Ease | 77 | 61 | 77 | 26 | 26 |
| Ease | Gather | 73 | 67 | 71 | 16 | 30 |
| Gather | Equal | 47 | 33 | 47 | 20 | 3 |
| Ease | Equal | 20 | 18 | 15 | 0 | 0 |
| Equal | Ease | 14 | 14 | 8 | 0 | 2 |
| Equal | Gather | 6 | 6 | 4 | 0 | 1 |

Rows can overlap. The second count permits multiple errors of the same kind but no other confusion. Corrections require every incident type to be right. For the two directions of the ease–gather confusion, 61 and 67 panels respectively had only that confusion and could be repaired in the current bank. The two sets are disjoint. They account for 128 of the 218 failures.

The reference and the retained assignments **stay fixed to Original**. Mode corrected 61 panels but lost 75 previously right. Interval corrected 59 and lost 65. Their resulting totals of 289 and 297 differ in interpretation from scores after re-solving and rematching. The selection test does not count them as improvements in geometry. Keep Original. Before learning a new selector inspect whether the dominant confusions lie near the [1.10 harvesting convention](ease-semantics-results.md) and whether substituting the intended relation changes the permitted lengths beyond tolerance.

## Replay

Use the [panel role bounds](panel-role-limits-results.md) and the Typed variable setup. Run `twice scripts/audit_panel_kind_errors.py "$star" "$paired" "$refs"` or one full invocation with `--published`. Pilot and full receipts begin 8b5936d4 and b797c353.
