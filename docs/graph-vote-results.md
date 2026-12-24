# A better vote for connections did not yield more verified patterns

[Protocol](graph-vote.md) · [Scores](../reports/graph_vote_scores.csv) · [Paired changes](../reports/graph_vote_pairs.csv) · [First obstructions](../reports/graph_vote_transfer.csv) · [Decision](../reports/graph_vote_gate.csv)

**Keep the original planner.** Vote improved the panel multigraph over First by 22 designs but lost one complete signed correspondence. The net change in signed verification was zero. All arms generated and projected all 500 development drawings. First and Vote differed on 78 action streams. Reusing existing Joint drawings and identical streams left 277 new drawings to compute.

| Planner with Late | Graph | Complete | Signed initial | Signed verified | Signed Joint | T2 | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint | 316 | 181 | 171 | 85 | 72 | 123 | 73 | .742812 | .768804 |
| First | 308 | 184 | 177 | 86 | 70 | 126 | 72 | .739545 | .761267 |
| Vote | 330 | 185 | 176 | 86 | 69 | 127 | 64 | .741213 | .769192 |

Scores CSV stores the **sums** of per-design IoU and F1 in millionths. Divide by group size and one million for the means. Vote gained one signed verification and lost one versus First. Stitch F1 increased by .007925 (paired 95% design interval +.000669 to +.015446). Vote resolved 13 cutting failures and introduced five.

On the primary group of 338 designs requiring gathers, signed matches fell from 84 to 82, with one gain and three losses (−0.59 percentage points, interval −1.78 to +0.59). The number of structures reached decreased from 36 to 35. Joint reached 31. Both First and Vote verified the same 23 designs and achieved signed Joint on the same 16 in this group. Late improved over equality in just four structures with either planner. No planner verified any of the 111 unfamiliar contours.

## Where did the new graphs go?

Of the 30 graph hits Vote gained over First, five had incompatible signed sewing order. Of the other 25, geometric matching failed on 22, two failed later verification and one verified. Of the eight graph hits removed by Vote, First verified one. The gain group contained 26 gather-bearing designs, including 20 of the 22 geometric failures and zero signed verifications. This motivates checking whether any one consistent alternative map could actually make all lengths reachable. No reassignment is allowed in the reported scores.

## Reproduction

Use the [existing inputs](redraw-replay.md) and the [Interval fit](ease-veto.md). Run `python -B -m experiments.structure.draw_graph_vote "${d[@]}" "${heads[@]}" "$interval" "$star" "$paired" --published`, then `python -B -m experiments.structure.grade_graph_vote "$star" "$paired" "$refs" --published`. Prediction code `41015586`, full digest `5c9fd19f577f259b06ca1e567608f4c49b525d61a12335cb5a4c29aad96fe937`. Grading code `2f7081cb`, full digest `c8df1be7cf15ecef87f07f7a431ba0cbaa8e62bb2aeaa77b2894ed2666858de7`.
