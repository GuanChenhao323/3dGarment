# Independent verification after equalizing the vertex envelope

[Protocol](radius-rematch.md) · [Scores](../reports/radius_rematch.csv) · [Transitions](../reports/radius_rematch_pairs.csv) · [Overlap](../reports/radius_rematch_cross.csv)

These are the same 177 exact image plans and [privileged interventions](timing-radius-results.md). We reused the [independent matches](timing-rematch-results.md) for Late and Full. Wide used the unchanged Late initial geometry and instructions, with a larger allowed radius derived from Full. Before grading changed steps we reproduced the original initial correspondence and Late scores. All 177 outputs were valid in all three conditions.

| Arm | Fixed checks | Complete initial | Signed verified | Signed Joint | T2 | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Late | 102 | 118 | 89 | 89 | 99 | 15 | .788818 | .879131 |
| Wide | 152 | 118 | 104 | 104 | 121 | 14 | .784914 | .872747 |
| Full | 159 | 121 | 115 | 115 | 128 | 16 | .789453 | .888802 |

Increasing the radius alone gained 15 signed verifications with no losses. Full and Wide shared 103 passes. Full gained 12 and lost one. Five gains and the one loss involved an incomplete initial assignment on the losing side. For the other seven gains both sides had complete initial assignments. The comparison does not isolate a solver effect. Even with complete initial assignments, the matched operands, starting coordinates, permitted changes of direction and later matches can differ. Full also had two more cutting failures than Wide.

## Where did the 48 recoveries go?

Of 57 fixed-map gains, Full passed signed verification on 25 and Wide on 15. They shared 14. Each had 25 complete initial matches but only 21 were the same designs. On the 48 where both passed fixed-map length and cutting, Full verified 20 and Wide verified 15. Among Wide's 33 failures here, 27 lacked complete initial correspondence and six failed the later verification. Across the four new exact image plans, Wide had no verification and Full had one.

Only 15 of the 48 fixed-map recoveries by widening the late radius survived the ordinary checks. The fixed-map result describes geometrical reach at assigned addresses. Replacing independent verification by this check would obscure failures on the same designs. Neither arm is available at inference. The [autonomous comparison](blind-radius.md) uses predicted commands and a predicted envelope.

Run `experiments/structure/radius_rematch.py ROOT PAIRED REFS` after S147 and S148. Append `--published` to replay the case records and tables. Implementation b450c136. Full receipt `48246a0a147c2133f3ff8d103b445de98b2f29a7910347329881e8a442df4a08`.
