# S467. Native edit targets on independently matched drawings

We used native parameter changes to identify groups of gathers, then asked whether the original cuts already supported those groups. The [fixed comparison](edited-join-transfer.md) includes 111 development images with unfamiliar contours, of which 42 have unfamiliar graphs. The 152 changes to actual arc-length ratios occurred on 73 designs. Multiple edits on a design are dependent. The original edits never enter generation or projection. This study assesses the original joins before any edit.

## Same drawing, two notions of correspondence

On the Coupled drawing, the [S465 named test](edit-address-capacity-results.md) found all pairs for 81 changes. The archived geometric assignment found all pairs for 24, including seven missed by name. Only 17 were present under both assignments. The other 64 named successes and 64 failures under both rules have different implications for methods that require specific stitch addresses. All 24 geometric matches preserved the affected flips. On the unfamiliar graphs the named test found 36 of 68, the geometric test seven, and both five. The [assignment table](../reports/edited_join_maps.csv) includes declaration responses. The [crossed comparison](edit-map-crossing.md) separates the choices of panels and edges.

## Independent 8B generations

On each drawing, the original geometric assignment locates the affected reference pairs and transfers the target donor onto each. Counts below require every affected pair, including correct flip. A correct role requires the gathering operation and correct donor. Command additionally requires a ratio within 3 mm on the original target receiver. Satisfied requires the observed sewing lengths to meet the reference ratio on the generated drawing. Stable further requires the same directed assignment after rematching. Raw drawings have no issued operation in this test.

| Drawing | Policy | Oriented | Role | Command | Satisfied | Stable | Stable with correct commands |
|---|---|---:|---:|---:|---:|---:|---:|
| Geometry | Raw | 15 | — | — | 1 | 1 | — |
| Geometry | Equal | 15 | 0 | 0 | 0 | 0 | 0 |
| Geometry | Procedure | 15 | 15 | 1 | 3 | 2 | 0 |
| Program | Raw | 18 | — | — | 0 | 0 | — |
| Program | Equal | 18 | 0 | 0 | 2 | 0 | 0 |
| Program | Procedure | 18 | 16 | 0 | 2 | 1 | 0 |
| Program | Emitted | 18 | 11 | 1 | 2 | 1 | 0 |

All rows use 152 changes. The [complete scores](../reports/edited_join_scores.csv) include generation failures. Geometry rejected ten designs covering 16 changes. It had no affected pair for 119 changes including the rejections, some but not all for 18, and every pair for 15. Program rejected seven designs covering 13 changes. The corresponding counts are 102, 32 and 18. No complete 8B design in this subgroup verified under any policy. On the 68 changes with unfamiliar graphs, Geometry and Program matched five and seven complete groups respectively.

Emitted and Procedure achieved the same single Stable success on Program. Compared with Procedure on Geometry, Emitted gained one and lost two (−0.66 percentage points, paired 95% interval −3.11 to +1.39). Neither recovered a Stable success with all commands correct. The [paired comparisons](../reports/edited_join_pairs.csv) resample whole garments. An all-zero empirical difference gives a degenerate bootstrap interval and cannot establish equivalence.

## Decision

Under the original transfer, even perfectly chosen instructions could target fewer than half the changes on each initial drawing. Prioritize locating the joins over another numerical adjustment. This statement is conditional on the chosen correspondence. An unmatched stitch is insufficient evidence that a physical join is absent. The unchanged [paired 8B study](paired8-results.md) evaluates all 500 images independently of this subset.

## Reproduction

Use the [S464 inputs](query-gather-response-results.md#reproduction), [Coupled archives](corner-requests-results.md), [8B validation and address directories](contour-amount-results.md#reproduction) and [S450 replay function](repeated-presence-results.md#reproduction). The first eight and the full population were each replayed. Projection results come from the archived development vertices and rematching records. The reader checks the 10 mm budget. No reserved inputs enter the readout.

```bash
run_stage experiments.structure.edited_join_transfer "$ROOT" "$PAIRED" "$REFS" "$SRC" "$val" "$addr"
python -B -m pytest -p no:cacheprovider -q tests/test_edited_join_transfer.py tests/test_edited_join_tables.py
```

Protocol 9a8eca0f, implementation 847a71e9, checked tables 352c9277. Full output digest `d19c6cb1d3be845701e5fc57eb82c22f30b0f4c83788a261a21e94247f5b5711`.
