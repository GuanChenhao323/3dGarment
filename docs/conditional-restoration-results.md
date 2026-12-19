# Removing the reference selection preserves one recovery

[Protocol](conditional-restoration.md) · [Scores](../reports/condrestore_scores.csv) · [Paired differences](../reports/condrestore_pairs.csv) · [Contour groups](../reports/condrestore_clusters.csv) · [Switches](../reports/condrestore_switches.csv) · [Diagnostic audit](../reports/condrestore_audit.csv)

We used the previous model's conditional probability of passing the length check to choose the amount on **every** restored gather. The drawing step had no access to the reference-selected subset. Each arm considered 104 restored sites in 73 designs. At eight sites the median was already the chosen amount. The remaining 96 changes affected 69 designs. Identical requests shared a solution, leaving 87 new design and command combinations across both arms.

## Independent outcomes on all 500 images

| Policy | Complete | T2 | Verified | Joint | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 181 | 115 | 60 | 80 | .740994 | .769419 |
| Restore | 185 | 211 | 120 | 56 | 83 | .736036 | .764638 |
| RestoreMode | 185 | 212 | 121 | 57 | 83 | .735944 | .765292 |
| Protect | 185 | 212 | 120 | 60 | 82 | .736047 | .764507 |
| ProtectMode | 185 | 213 | 121 | 61 | 82 | .735946 | .765350 |

All designs returned valid results. Each new policy gained one verified and one joint pass relative to its predecessor and lost none. The same design passed under both new policies, the earlier selected Mode and the reference Exact intervention. ProtectMode added four joint passes relative to RestoreMode without changing which designs verified. These four depend on removing low-probability gathers. Only one additional joint pass relative to Protect is attributable to changing the amount.

There were 42 original matches among 104 sites. Of the 40 confirmed gathers, 38 received a different amount. In both arms the four new passes and two lost passes left four within tolerance. On matched seams outside the restored sites, RestoreMode gained one pass and lost three. ProtectMode gained none and lost one. Thus the two extra true-gather passes did not translate to two extra passing seams overall.

## Decision

**Keep Free.** Against Free, ProtectMode gained seven verifications and lost one. The change was +1.2 percentage points. The 95% interval resampling individual designs was +0.2 to +2.4 points. Resampling the 325 oriented contour groups gave −0.20 to +2.71 points. Only four groups had a positive verification balance and one had a negative balance. Joint success gained two and lost one, with a contour interval of −0.45 to +0.85 points. Cutting failures rose by two, IoU fell by .00505 and F1 by .00407. On the 111 training-unseen oriented contours, Free and ProtectMode both verified seven designs and achieved four joint successes. These targets come from the same development set, with no new evidence of library-external coverage.

This study resolves whether the selected improvement survives removing the privileged selection. It does not establish generalization or superiority of a model retrained to predict operations. Repeatedly tuning the 97 choices on this set would provide little information. A more useful question is whether the input distinguishes the intended amounts on otherwise similar patterns, and whether a model can identify the correct partners before coordinate optimization.

## Reproduction

Use the [original arguments](material-choice-results.md#reproduction) and the [role protection](protect-gathers-results.md) and [cardinality](material-stages-results.md#reproduction) predictions. The grading stage alone additionally consumes the [35-design archive](restored-amounts-results.md). Keep the order below.

```bash
for flag in --first ""; do
  nice -n19 "$py" -B scripts/conditional_restoration.py "${render[@]}" ${flag}
done
for flag in --first ""; do
  nice -n19 "$py" -B scripts/grade_conditional_restoration.py "$root" "$paired" "$refs" ${flag}
done
```

The drawing pilot and final receipts begin with `8211f703` and `d73a1288`. Grade receipts begin with `b64c77df` and `ca2faf17`. Use `--published` on each stage to replay generation and rebuild the six tables from archived scores and original-address measurements. Use `--recompute` on the grader for fresh matching of all previously uncached outputs.
