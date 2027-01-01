# S447. Drawing with the revised program mainly restores compliance with the model's own requests

[Protocol](draft-feedback.md) · [Raw and solved scores](../reports/draft_feedback_scores.csv) · [Paired changes](../reports/draft_feedback_pairs.csv) · [Controls](../reports/draft_feedback_controls.csv) · [Correspondence](../reports/draft_feedback_maps.csv) · [Fidelity](../reports/draft_feedback_gains.csv) · [Trace](../reports/draft_feedback_trace.csv) · [Crossing](../reports/draft_feedback_crossing.csv) · [Timing](../reports/draft_feedback_gate.csv) · [Decision](../reports/draft_feedback_decision.csv)

**Decision.** Keep the existing generator. Using draft feedback at both stages gained one Joint success over late use alone, with no loss (+0.20 percentage points, 95% paired interval 0 to +0.66 over 325 contour groups). The interval includes zero. T2 lost one net pass. Feedback also fell two Joint passes short of the previous count policy.

## What information changed?

[PatternGSL](https://arxiv.org/html/2606.24564v1) records which panel edges to join. [SewFusion](https://arxiv.org/html/2609.23548v1) separates topology prediction from continuous panel generation. Here we ask whether an additional free draft can help select a length relation that should influence the next drawing.

Height predicted panels, edges, partners, flips and initial instructions from each image. Free drew an unconstrained pattern. The second reader saw pairs of predicted edges and their sewn neighbors. To rank each candidate bundle of instructions we added the mean log probability of its roles under the reader to its Height score. The selected bundle carries training median amounts. This still uses a named vocabulary and cannot change the predicted partners.

Graph learned from procedural declarations. Proxy used the same architecture with labels inferred from geometric measurements. Both use a planner already trained with declarations. The comparison tests additional supervision in the second reader. [S437](draft-role-graph-results.md) used predicted coordinates on supplied training structures. The 500 development images supplied neither structure nor geometry. No reference answers entered either generator.

The first letter determines the requests used to draw the starting coordinates with Coupled. The second determines the requests supplied to the 10 mm L1 endpoint solver. H uses the original Height program. F uses the selected reader's revised program. HF and FF send identical instructions to the solver. FH reverses the intervention. The [S324 timing code](count-conditioned-drawings-results.md) uses the internal key `a` for the second policy. Here this slot holds the revised list. We use `f` in the aggregate tables to distinguish it from the original count policy.

![Crossing drawing and execution](../paper/draft_feedback.svg)

## Same 500 development images

| Reader and timing | Complete | Correct commands | Own requests | T2 | Verified | Joint | Cutting failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HH | 196 | 96 | 477 | 164 | 103 | 96 | 86 | .743566 | .761920 |
| Graph HF | 196 | 97 | 377 | 166 | 102 | 96 | 85 | .743105 | .760314 |
| Graph FH | 194 | 96 | 376 | 163 | 102 | 96 | 83 | .743498 | .762970 |
| Graph FF | 194 | 97 | 473 | 165 | 103 | 97 | 82 | .744172 | .761941 |
| Proxy HF | 196 | 96 | 377 | 167 | 102 | 96 | 85 | .743313 | .761244 |
| Proxy FH | 193 | 96 | 375 | 163 | 102 | 96 | 85 | .743488 | .762014 |
| Proxy FF | 193 | 96 | 473 | 165 | 102 | 96 | 84 | .744221 | .762229 |
| Global count AA | 193 | 99 | 478 | 168 | 105 | 99 | 86 | .742415 | .761362 |
| Training mode | 186 | 92 | 479 | 150 | 102 | 92 | 73 | .736627 | .751770 |
| Equality | 192 | 41 | 480 | 231 | 100 | 41 | 90 | .730097 | .749824 |

Every policy returned a drawing and a solution on every image. Joint requires verification, agreement with every reference command on the initial geometric correspondence and compliance with the actual issued instructions. The final projection limit applies separately around each generated drawing. Graph revised 153 lists and redrew all 153 patterns. The largest change to a starting vertex was 328.804 mm. The 82 changes in initial correspondence produced two complete matches and lost four. None of those 82 changed Joint.

## Which gains actually survive?

From Graph HF to FF, 96 more designs met their own requests and none lost that property. Among these 96, the initial map was incomplete on 79 and the command list was wrong on 16 others. The remaining design passed Joint. Only 45 of 96 preserved both IoU and stitch F1, excluding that one Joint gain. All 96 involved a change of more than 10 mm to at least one starting vertex. Across all images, Graph FF fixed five cutting failures and introduced two. Mean IoU changed by +.001067 (95% interval +.000238 to +.001960), stitch F1 by +.001627 (−.002956 to +.006495).

The retrospective crossing tracks the same images in the order HH, HF, FH, FF, with 1 indicating success. Of the 96 new self passes, 94 followed path 1001, one followed 1011 and one followed 0001. Thus 95 already met the original requests under HH. Relative to HH, Graph FF gained one self pass but lost five. The agreement of the drawing and execution policies accounts for most of the apparent gain over HF.

Graph FF had one more Joint pass than Proxy FF and two fewer than the global count policy. All 97 Graph FF Joint successes were among the 99 count successes. With 111 unfamiliar contours both FF readers passed Joint on five designs. Neither passed any of the 42 unfamiliar graphs. The initial layout, the choice of reference-compatible instructions and the second drawing remain separate limitations.

## Reproduction

Use [the S324 environment](count-conditioned-drawings-results.md#reproduction) with [the S437 readers and run_stage function](draft-role-graph-results.md#reproduction). The function runs eight cases, replays them, evaluates all 500 and replays the full set. Preserve the source CSVs in reports for the last comparison. Commands, drawings, sample IDs and mapping witnesses remain on the server.

```bash
DRAW=6704007b89c34a6d55784bb4a4c7cd67e131fb3fbec6490ce542829c7c3f20a7
GRADE=05c0c5c16a603e3f3b6f829d30b79fa6d2e8125831f7949842d669d454770fea
run_stage experiments.structure.draw_draft_feedback "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
run_stage experiments.structure.grade_draft_feedback "$star" "$paired" "$refs" "$DRAW"
python -B -m experiments.structure.verify_draft_feedback "$star" --full
python -B -m experiments.structure.trace_draft_feedback "$star" "$GRADE" --full --published
python -B -m experiments.structure.cross_draft_feedback "$star" --full --published
python -B paper/plot_draft_feedback.py
```

Protocol 778d0403, drawing a5980e19, scoring 140e660f, trace bedbcbf0, table checks ee101bd6 and crossing 5993cbeb. The initial scoring replay compared all 500 per-image records before stopping at the missing repository copy of the first CSV. After publishing the tables we ran the same final checks on the eight and 500 sealed records, rebuilding all seven grading tables and the outcome trace. This last step did not rerun optimization.
