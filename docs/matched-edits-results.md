# Matched training contexts did not identify the model's mistakes

[Protocol](matched-edits.md) · [Implementation](../scripts/audit_matched_edits.py) · [All fits](../reports/matchededit_scores.csv) · [Error types](../reports/matchededit_types.csv)

**No blind selector follows from this test.** We compared the true named graph with the generated graph only after an independent anonymous graph error. In the three Typed runs on the same 500 development images, the reference won 211 paired comparisons using the real query and 251 with a different query. The shifted count is a control for query dependence on selected errors. It does not estimate performance on independent images.

| Cohort and required decision | Errors | Both options observed | Also paired in a shared context | Paired real / shifted | Unpaired real / shifted |
|---|---:|---:|---:|---:|---:|
| All, whole difference | 564 | 549 | 490 | 211 / 251 | 289 / 229 |
| All, every component separately | 564 | 553 | 399 | 117 / 142 | 255 / 199 |
| Unseen contours, whole | 249 | 237 | 207 | 95 / 113 | 104 / 91 |
| Unseen contours, separate | 249 | 240 | 190 | 66 / 78 | 83 / 76 |
| Novel graphs, whole | 110 | 101 | 82 | 27 / 38 | 40 / 44 |
| Novel graphs, separate | 110 | 103 | 73 | 17 / 18 | 26 / 37 |

For 28 of the 110 novel graph errors there was no exact paired comparison for the whole difference. For another 55, the test was available and did not prefer the reference. The paired contrast against rotation was negative in each seed (−4, −5, −2). Of the 40 partner errors after getting the panel roster right, 37 were paired, but only eight favored the truth compared with 15 on shifted queries. These observations do not show that partners cannot be inferred from an image. We conditioned on the existing model already having failed on this image.

Splitting changes can remove support: during the test of one component all other entries must now match between training examples. A pair differing in two components together may have no counterpart differing in either alone. Unpaired comparisons on all errors showed a gain over rotation which did not recur on novel graphs. No additional fits were run.

Use the [original variables](typed-links-results.md#replay) with the [realized graph audit](realized-graph-errors-results.md). Run `twice scripts/audit_matched_edits.py "${d[@]}" "$star" "$paired" "$refs"` or replay with `--published`. Receipts begin 0e09e61c and 53903825.
