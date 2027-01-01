# S465. Where the generated joins limit an edit

[Protocol](edit-address-capacity.md) · [Implementation](../experiments/structure/edit_address_capacity.py) · [Complete table](../reports/edit_address_capacity.csv)

Of 152 native parameter changes that moved an actual arc-length ratio, 56 had every affected directed gather in the predicted variable set. The original question concerned a responding seam in only 28 of those 56. The [S464 training rule](query-gather-response-results.md) recovered all peers on 16 of the 28. Perfect filtering adds at most 12 while keeping that question. A further 28 edits have all targets present but require a different starting point. No second question was asked.

## How much is missing?

Each row relaxes one requirement on the same predicted layout. Counts are cumulative, with the whole affected set required in each edit. A reference chooses which seams are relevant. The targets include 547 directed occurrences across 152 native edits to 73 designs. The parent cohort has 111 unfamiliar contours. Edits are repeated within designs.

| Permitted addresses | Complete edits / 152 | Added | Individual targets / 547 | Complete edits on unfamiliar graphs / 68 |
|---|---:|---:|---:|---:|
| Predicted variable gathers with the right donor | 56 | 56 | 299 | 25 |
| Include fixed gathers | 56 | 0 | 299 | 25 |
| Allow either direction on a gather | 56 | 0 | 306 | 25 |
| Any operation at the correct edge pair | 81 | 25 | 392 | 36 |
| Both edges sewn somewhere | 112 | 31 | 464 | 51 |
| Both edge indices exist | 115 | 3 | 467 | 52 |
| Both panel names exist | 124 | 9 | 479 | 58 |

Reversing donors alone cannot complete another edit. At the original addresses, allowing an operation change raises coverage above half for the first time. Of the 71 remaining misses, 31 have all the named edges sewn to some partner but lack a required pair. Another 28 lack a required panel name. We cannot conclude those panels are geometrically absent. Names, edge numbering and subdivision can differ.

Ignoring edge indices but requiring enough distinct stitches between each pair of named panels admits 113 edits, including 49 on unfamiliar graphs. This parallel test admits 32 edits beyond the correct pair check. It omits cyclic order and says nothing about feasibility. Among the 39 edits activating the original question, the same relaxation admits 37 compared with 28 at the correct edge pairs.

For the declaration endpoint, 62 of 164 responding edits were possible under the original variable tags, 87 with operation alternatives and 122 with just the panel-pair multiplicities. The two endpoints agree on the direction of the bottleneck.

## Decision

Do not fit a recipient filter restricted to the original variable-gather predictions. The [next study](edit-scope-proposals.md) ranks multiple whole groups on existing pairs, including alternatives to emitted operations. It tests whether the model can offer the intended group for selection. It cannot establish which edit the designer wants.

## Reproduction

Use the [S464 environment and source archive](query-gather-response-results.md#reproduction). The first eight and 111 were each replayed. Every full run reproduces the previous intervention results before checking the new table.

```bash
run_stage experiments.structure.edit_address_capacity "$ROOT" "$PAIRED" "$REFS" "$SRC"
python -B -m pytest -q -p no:cacheprovider tests/test_edit_address_capacity.py tests/test_edit_address_tables.py
```

Protocol 2eab7444, implementation 91e50b97, aggregate checks ccad78d7. Pilot digest `b60c1b07fee27e1e6d6f972528c1d6fead700641896586eb92f2e6799cdf2143`, full digest `05cac9e20b18a6f0c977b12091d3d8158d36ca70ef0439a7a4aa196cb465c05f`.
