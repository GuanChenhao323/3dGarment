# Withholding descriptions and recombining image plans

[Fixed-weight intervention](silent-caption.md) · [Local changes](caption-blocks.md) · [Matched menu scores](paired-menus.md)

![Fixed-weight and menu contrasts](../paper/description_effects.svg)

The original [caption experiment](caption-topology-results.md) changed both inputs and fitted models. Removing a description from the same fitted model isolates its effect at inference. We retained all 500 images, including 112 never queried and 51 without a usable description. The same Caption model encountered missing descriptions during training. Descriptions were filtered for measurements but may convey information derived from the drafting program.

## What changes at fixed weights?

| Reference stratum with description | Images | Joint | Silent | Caption | Gained / lost from Silent | Transfer |
|---|---:|---:|---:|---:|---:|---:|
| Familiar contour |271|199|186|208|35 / 13|193|
| Familiar graph, unseen contour |43|21|15|16|5 / 4|17|
| Unseen graph |23|2|1|3|2 / 0|2|
| All described |337|222|202|227|42 / 17|212|
| Full cohort including missing |500|316|301|326|42 / 17|306|

Each hit is an anonymous panel multigraph match. Silent removes the description from Caption while retaining the image and all weights. The remaining difference from Joint includes all changes in fitting and model inputs. The 163 inputs with no description reproduced the original Caption scores exactly. On described inputs the text intervention gained 7.42 percentage points (95% interval by signed contour group +3.14 to +12.07). The two contrasts explain the full-cohort difference of ten graph hits. Switching from Joint to Silent lost 15 net hits, then adding aligned descriptions gained 25. At fixed weights most of the net gain came from familiar contours (22 of 25).

On the prespecified 43 cases with a familiar graph and an unfamiliar contour the effect was +2.33 points (−11.63 to +16.28). Silent lost eight Joint successes and added two. Adding text gained five against Silent and lost four. Of the 22 Joint misses, Caption recovered four, each of which Silent also missed. Nine of the 21 Joint hits were lost by Caption. Thus the net improvement against Silent does not establish that text offsets the loss against the image baseline. Of the nine Joint hits lost by the earlier [Cache model](graph-normalization-results.md) in these 43, Caption got three right, only one of which Silent missed. Fourteen of the 43 defeated all five policies Joint, Silent, Caption, Transfer and Cache. The same held for 18 of 23 described unseen graphs.

Transfer adds the difference between Caption and Silent logits to Joint. Compared with Joint, its exact signed contours improved from 177 to 198 but graph recovery fell by ten. Adding the wrong description change gave 228 graph hits. This large penalty for contradictory information does not measure the benefit of correct text. [Outcome counts](../reports/silent_scores.csv) · [Paired changes](../reports/silent_changes.csv) · [Coverage](../reports/silent_coverage.csv) · [Screen](../reports/silent_decision.csv).

## Can text help locally without displacing a better image prediction?

Treat Joint and Caption as two parents. In each group, a binary decision chooses which parent supplies the panel mask or bundle of seams. As in the [port audit](port-exchange-results.md), every endpoint changing owners imposes equality of the two decisions. The resulting connected components can move independently under the port equations. We recheck the global action limits. Graph accepts a block if Silent and Joint agree on the panel presences or pair counts that change. A block changing neither requires exact agreement on old options. Fine always requires exact agreement. Wrong substitutes a rotated description. These interventions skip all absent descriptions.

Graph accepted 151 of 333 candidate blocks, changing 108 action sequences with no global fallback. All 275 graphs correct under both parents remained correct. It kept 22 of the 41 Joint-only hits and acquired 25 of the 51 Caption-only hits. No additional hit came from the 133 where both failed. It recovered 322 graphs against 321 for Fine and 256 for Wrong. The difference against Joint was +1.2 points (−1.33 to +3.75 by contour group) and against Caption −0.8 points (−3.39 to +1.81). In the 43-case stratum Graph acquired all four Caption-only hits and lost four of nine Joint-only hits. Fine recovered 24/43 in an auxiliary comparison.

We also allowed a reference-informed selector to search across **all** blocks, including on cases lacking text. In seven of the 133 joint failures at least one legal combination could recover the graph. Four had descriptions. No search was unresolved. The resulting upper bound on correct multigraphs using the parents' actual choices is 374/500 (367 by picking whole plans). This is an opportunity bound under this fixed naming and pairing scheme. It says nothing about correct coordinates or individual rules. [Outcomes](../reports/blocks_scores.csv) · [Changes](../reports/blocks_changes.csv) · [Transitions](../reports/blocks_flow.csv) · [Accepted blocks](../reports/blocks_edits.csv) · [Decision](../reports/blocks_decision.csv).

## What does expanding the menu add at identical scores?

For each named group we averaged Joint and Caption logits without calibration. The restricted solver chooses the higher scoring parent for each minimal block. None hit the enumeration cap. Open can also choose any other training option. SilentOpen removes text before averaging and uses the full menu. No cases were rejected. All three policies use two fitted models. The original Joint baseline uses one.

| Policy | Graphs / 500 | Exact signed contours / 500 | Familiar contour graphs / 389 | New contour, familiar graph / 69 | Unseen graphs / 42 |
|---|---:|---:|---:|---:|---:|
| Joint |316|177|279|31|6|
| Caption |326|206|296|25|5|
| Restricted |336|212|301|31|4|
| Open |336|214|300|32|4|
| SilentOpen |314|183|286|25|3|

Open gained 39 graphs and lost 19 against Joint (+4.0 points, 95% interval by contour group +1.19 to +7.01). Against Caption it gained 26 and lost 16 (+2.0 points, −0.45 to +4.54). Against SilentOpen it gained 36 and lost 14 (+4.4 points, +1.67 to +7.28). On the 43 described cases of primary interest, the effect of providing text after score averaging was eight gains and one loss against SilentOpen. This exploratory contrast comes after inspecting the earlier single-model intervention. It returned to 21/43 graph hits, the original image-only total.

Open used 210 additional choices across 52 images. It changed the anonymous action stream in 51 cases. On 24 of the 52 images Open recovered the graph, but the extra choices were demonstrably necessary on only three. Both parents were wrong there and no combination of their options could match the reference. Two had familiar contours and one was in the 69-case stratum. None involved a novel panel graph. Restricted recovered zero of the seven additional possibilities identified by enumeration. Open gained four graphs over Restricted and lost four (0 points, −1.13 to +1.13 by contour group).

Thus additional options made three actual hits possible while producing no net multigraph gain at the same scores. The larger difference against Joint cannot be credited to opening the menu. Both two-model decoders lost two novel graphs on net against Joint. Neither the extra-support criterion nor the drawing criterion passed. Stop this fusion variant. [All scores](../reports/menus_scores.csv) · [Necessity audit](../reports/menus_access.csv) · [Paired changes](../reports/menus_pairs.csv) · [Decision](../reports/menus_decision.csv).

## Reproduction and limitations

Use the [single-thread setup](boundary-role-results.md#replay) with the original [caption predictions](caption-topology-results.md#reproduction) and [graph normalization study](graph-normalization-results.md#reproduction) in the same private root. No new shared data reads are needed for text. Run the first six stages on fresh outputs. The subsequent checks recompute the archived decisions and grades and verify the public aggregates. See [dated receipts](../reports/daily/2026-12-19.md).

```bash
twice scripts/plan_silent_caption.py "${d[@]}" "$star"
twice scripts/grade_silent_caption.py "$star" "$paired" "$refs"
twice scripts/plan_caption_blocks.py "$star"
twice scripts/grade_caption_blocks.py "$star" "$paired" "$refs"
twice scripts/plan_paired_menus.py "$star"
twice scripts/grade_paired_menus.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/plan_silent_caption.py "${d[@]}" "$star" --replay
"${cpu[@]}" scripts/grade_silent_caption.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plan_caption_blocks.py "$star" --replay
"${cpu[@]}" scripts/grade_caption_blocks.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plan_paired_menus.py "$star" --replay
"${cpu[@]}" scripts/grade_paired_menus.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_description_effects.py
git diff --exit-code -- paper/description_effects.svg
```

The three sequential experiments reuse the same development split. Their 10,000 paired resamples at seed 1212 do not cover refitting or correct for multiple comparisons. The 43 described cases come from the previously identified stratum of 69. New signed contours can reflect a different subdivision of a free edge. The 42 new anonymous graphs need not be outside the component library. All comparisons concern structure before coordinate generation, execution or assembly.
