# S466. Ranking complete edit scopes on an image-generated pattern

The [registered experiment](edit-scope-proposals.md) asks which directed stitches could share a control. The proposals describe membership. They contain no new values and cause no edits. The [native interventions](query-gather-response-results.md) are available only to the evaluator.

## From observations to proposals

The 10,000 training garments contained 52,278 variable gathers. Within each garment we grouped the directed stitch addresses that had the same serialized ratio above 1.10. The 16,524 observed sets reduced to 1,020 distinct groups. Coincident values can group unrelated parameters, and a single edit can affect multiple ratios.

A [candidate](../experiments/structure/edit_scope_proposals.py) is one intact group with every named pair present in the original Height prediction. Pairs scores how frequently the group occurred among training garments with all its pairs, adding one success and one failure. Hard filters out groups that contradict any predicted variable-gather direction. Soft keeps the full candidate set and multiplies the Pairs score by the geometric mean of the corresponding probabilities across affected bundles. Within each bundle the same label must satisfy all requested directions at once. Prior replaces image probabilities by training frequencies. Panel simply groups the generated variable gathers by the two ordered panel names.

## Which changes appear among the suggestions?

Each method can propose three distinct sets. We [check membership](../experiments/structure/grade_edit_scope_proposals.py) against all changing directed addresses for each intervention. Edits can repeat on one design. A correct suggestion is one that covers the complete observed response without adding any address.

| Method | First / 152 | First three / 152 | Designs hit / 111 | Shown | Observed among shown | First three on unfamiliar graphs / 68 |
|---|---:|---:|---:|---:|---:|---:|
| Panel | 0 | 0 | 0 | 274 | 0 | 0 |
| Hard | 22 | 36 | 26 | 243 | 31 | 15 |
| Pairs | 20 | 38 | 29 | 320 | 33 | 14 |
| Prior | 20 | 39 | 30 | 320 | 34 | 15 |
| Soft | 22 | 38 | 28 | 320 | 33 | 15 |

The table uses actual arc-length ratio changes. Observed counts each suggestion once per garment, even if it explains multiple changes. Unobserved suggestions include designs without an available native intervention. They cannot all be treated as incorrect. For declaration changes Soft and Pairs both recovered 41 of 164 with up to three suggestions. The [complete scores](../reports/edit_scope_scores.csv) use budget zero for the unlimited dictionaries.

Relative to Pairs, Soft gained four and lost four edits (0.0 percentage points, paired 95% interval −3.60 to +3.73). Against Hard it gained three and lost one (+1.32 points, −1.20 to +4.05). The [intervals](../reports/edit_scope_pairs.csv) use 10,000 paired resamples of garments, keeping their edits together. Membership in the first three describes a choice available to a designer. These counts do not demonstrate automatic selection.

## Decision

Of 152 observed changes, [71 lack a required named pair](edit-address-capacity-results.md), four have all pairs but lack a complete dictionary entry, and 39 have an entry outside Soft's first three. The other 38 have an exact suggestion. The full dictionary supplies 77 hits at the cost of 1,749 suggestions. On the 68 changes involving unfamiliar graphs the corresponding losses are 32, one and 20, leaving 15 hits. The 42 unfamiliar graphs come from the same procedural source.

The [gate](../reports/edit_scope_gate.csv) fails. Soft did not beat the statistical controls, and Pairs missed the threshold of 41 hits on 81 addressable edits. Do not execute these suggestions. The [geometric transfer check](edited-join-transfer.md) tests how far the named-address limitation survives a different correspondence rule.

## Reproduction

Use the [S464 archive and shared input variables](query-gather-response-results.md#reproduction). Run the [S450 replay function](repeated-presence-results.md#reproduction) on a single CPU thread. The prediction stage contains 500 designs. The evaluation reads the 111 source archives in validation order, including the first eight for the pilot. Both stages were replayed.

```bash
SCOPES=29869394bc2db517d3f686e868b978822708d613ad1f05e15dfea1e4f60f8450
run_stage experiments.structure.edit_scope_proposals "$ROOT" "$PAIRED"
run_stage experiments.structure.grade_edit_scope_proposals "$ROOT" "$PAIRED" "$REFS" "$SRC" "$SCOPES"
python -B -m pytest -p no:cacheprovider -q tests/test_edit_scope_proposals.py tests/test_grade_edit_scope_proposals.py tests/test_edit_scope_tables.py
```

Protocol ccad78d7, predictions 1e6706cf, scoring f3e9a8da, checked tables a1439cc8. Scoring stdout digest `9157ee845fd7a21853fff724a72aebdf5f623f3026c2bd486a0e797fc92191ba`.
