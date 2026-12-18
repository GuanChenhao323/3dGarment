# Overall gains concentrate on familiar contours

[Training protocol](graph-normalization.md) · [Scores](../reports/normalization_scores.csv) · [Paired changes](../reports/normalization_pairs.csv) · [Decision](../reports/normalization_decision.csv)

![Differences between Cache and Joint](../paper/graph_normalization.svg)

The [exchange audit](port-exchange-results.md) motivated training on complete graph alternatives. The original Joint baseline has 277 independent groups and 3,050 fine choices. Pooling choices into panel presence and link multiplicity gives 609 local classes across the groups. Local adds independent coarse losses. Cache changes the auxiliary normalizer to compete over 2,357 distinct training graph vectors. Neither model has extra prediction parameters. Both use the original fine scores and exact-cover constraints at inference. This is an image-only task at test time.

| Split | Training | Both counts | Multigraph | Ordered sewn edges | Signed contour | Outside named cache |
|---|---|---:|---:|---:|---:|---:|
| All 500 | Joint |325|316|301|177|52|
| | Local |331|319|312|189|56|
| | Cache |330|322|309|195|64|
| Unseen contours 111 | Joint |41|37|29|6|38|
| | Local |35|32|28|8|37|
| | Cache |33|29|24|7|42|
| Unseen graphs 42 | Joint |8|6|4|4|22|
| | Local |5|4|4|4|21|
| | Cache |9|7|6|3|20|

Every model emitted 500 valid plans. Leaving the named cache can occur by a change of names alone. The four structural columns ignore names and keep the 42 novel multigraph cases inside the unseen contour set. The exact signed contour includes unsewn positions, cyclic sewing order and flips. None of the columns check metric coordinates.

## What changed

Cache gained 29 panel graphs over Joint and lost 23 (+1.2 percentage points, 95% interval by contour group −1.66 to +3.97). Against Local it gained 25 and lost 22 (+0.6 points, −2.10 to +3.31). On exact contours the Cache gain over Joint was larger (32 gains, 14 losses, +3.6 points, +1.16 to +6.07). Local also improved this secondary measure (23 gains, 11 losses). The difference between Cache and Local on exact contours was +1.2 points with interval −1.34 to +3.71. A complete graph normalizer has no clear advantage over the matched local auxiliary loss. Intervals are descriptive and omit training variance and multiple-comparison adjustment.

The effect reverses on unseen contours. Cache recovered ten fewer correct stitch counts than Joint on 111 images (6 gains, 16 losses, −9.01 points, −17.12 to −0.90). These include 56 undercounts compared with 44 for Joint. A post hoc partition isolates where to investigate next.

| Target stratum | Images | Graph hits, Joint / Local / Cache | Exact hits, Joint / Local / Cache |
|---|---:|---:|---:|
| Familiar signed contour |389|279 / 287 / 293|171 / 181 / 188|
| Familiar graph, unseen signed contour |69|31 / 28 / 22|2 / 4 / 4|
| Unseen graph |42|6 / 4 / 7|4 / 4 / 3|

The middle stratum loses nine graph matches under Cache even though its reference graphs are familiar up to relabeling. The drop cannot be attributed solely to graphs absent from training. The experiment does not establish whether the missing information is visible in the input. Neither new model cleared the drawing gate. Retain Joint as the original training control. Future tests of input information should explicitly separate the 69 designs from the 42 novel graphs.

## Reproduction

Start from the [boundary-role setup](boundary-role-results.md#replay) and [common drawings](role-drawing-results.md). Keep the shell variables, single CPU thread and private directories. The first four commands include the pilot and full runs. The last five replay the existing archives and rebuild the figure. Training checkpoints, model choices, drawings and per-case diagnostics stay on the server. [Run log](../reports/daily/2026-12-19.md).

```bash
twice scripts/audit_port_exchanges.py "$star" "$paired" "$refs"
twice scripts/train_graph_normalization.py "${d[@]}" "$paired" "$star"
twice scripts/plan_graph_normalization.py "${d[@]}" "$star"
twice scripts/grade_graph_normalization.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_port_exchanges.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plan_graph_normalization.py "${d[@]}" "$star" --replay
"${cpu[@]}" scripts/grade_graph_normalization.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_graph_normalization.py
git diff --exit-code -- paper/graph_normalization.svg
```
