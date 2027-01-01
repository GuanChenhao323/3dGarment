# S464. A shared current ratio does not identify which seams should change

[Protocol](query-gather-response.md) · [Evaluation](../experiments/structure/query_gather_response.py) · [Counts](../reports/query_gather_response.csv)

GarmentCode can assign a single coefficient to an interface or different coefficients to sections of it in the [version used for the source interventions](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/interface.py#L37-L52). The [previous program replay](gather-groups.md) started from each responding reference seam in turn. Here we give every design one question chosen in advance from a generated layout. We ask whether the other positions nominated by the generator actually respond to the same parameter change.

## Which edits can this question detect?

We checked the same 111 unfamiliar contours against the development manifest and all 975 directed gathers against the original harvest. Seventy-four designs had a recorded parameter to perturb. The 37 without one remain in the design count. On the 111 designs, S462 issued 96 requests and received 46 numerical answers for the original garments. No intervention here can change that selection.

| Outcome of a native edit | Responding edits / 165 | Designs | Selected seam responds | Active designs |
|---|---:|---:|---:|---:|
| Declared gather ratio | 164 | 74 | 43 | 37 |
| Actual arc-length ratio | 152 | 73 | 39 | 34 |

Each edit changes one original design parameter while holding the others and the body fixed. A response requires a change above 1e−6 in the declaration or 1e−5 in the ratio of donor and receiver arc lengths. There are 588 and 547 such responses respectively. The latter measure concerns the cut in the drafting program. We did not simulate cloth or use physical samples. Edits share designs and are not independent observations.

A question becomes active only if the chosen seam has the right named endpoints and donor and responds to that edit. The selected seam responded on 39 of 152 edits with actual arc-ratio changes. The other 113 receive no credit. Every active edit had at least one other changing gather.

## Which other gathers should change?

| Response | Recipients | Exact active edits | Correct peers | Extra | Missed | Designs with extra peers |
|---|---|---:|---:|---:|---:|---:|
| Declaration | Single | 0/43 | 0 | 0 | 119 | 0 |
| Declaration | Tied | 16/43 | 53 | 7 | 66 | 4 |
| Declaration | All | 9/43 | 96 | 191 | 23 | 31 |
| Arc ratio | Single | 0/39 | 0 | 0 | 102 | 0 |
| Arc ratio | Tied | 16/39 | 49 | 7 | 53 | 4 |
| Arc ratio | All | 9/39 | 83 | 175 | 19 | 28 |

A peer is a directed seam occurrence in an edit, excluding the selected seam. We count predictions on nonexistent reference addresses as extra. Correct peer membership does not establish the size of the required edit. All covers 83 of 102 real peers in active arc-ratio edits. The other 19 are unavailable even with perfect filtering of these proposed variable gathers. Tied omits another 34 available peers and still incorrectly includes seven. Its 16 exact edits occurred on 15 designs, compared with six designs for All. Relative to all responding arc-ratio edits, these two policies recovered 16/152 and 9/152.

## Decision

The [static comparison](one-gather-results.md) favored All for complete programs. Here the more selective rule recovers more exact sets. Neither rule recovers at least half of the active edits without adding false recipients. Keep the chosen drawing test unchanged and do not deploy either rule to propagate edits. A future shared parameter should be evaluated against responses to interventions, including cases where no preselected seam responds. Present-day agreement alone cannot validate the proposed dependencies.

## Reproduction

Use the [same server environment](repeated-presence-results.md#reproduction), the S462 receipts, and SRC pointing to the archived [program probe](gather-groups.md#reproduction) output directory. The source snapshot is `32d89d71bd975fa6ff66f7ac81fdeb667e2acb41fd03ad5a2492f051cb4e2310`. The source summary matches the [published archive](../reports/gather_sources_111.csv). No new source generation is needed.

```bash
run_stage experiments.structure.query_gather_response "$ROOT" "$PAIRED" "$REFS" "$SRC"
python -B -m pytest -q -p no:cacheprovider tests/test_query_gather_response.py tests/test_query_gather_tables.py
```

Protocol a914ee9d, implementation 146e64b9. Both pilot runs returned `a6f3dc404ca4af420a53fbf5feda596b5c4da8fab93d3b15e6be7b880ca3cfc9` for the first eight archived designs. The full replay checks the published table byte for byte.
