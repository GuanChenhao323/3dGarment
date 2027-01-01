# S468. Panel identity and edge numbering in edit correspondence

[Protocol](edit-map-crossing.md) · [Code](../experiments/structure/edit_map_crossing.py) · [Counts](../reports/edit_map_scores.csv) · [Contour costs](../reports/edit_map_costs.csv)

We held the generated coordinates, stitches and native interventions fixed. For each of 111 Coupled drawings, the geometric panel assignment from the original evaluator was paired with geometric edge matching or matching by edge index. The other two combinations used predicted panel names to identify the reference panels. The reader checked both original maps against their archives, including transferred endpoints and flips. We used one map per method and design across all edits.

## Which choice changes the result?

Among 152 edits affecting a ratio of sewing lengths, a group hit requires every affected pair in the original generation. The last column counts complete groups in the 68 edits on unfamiliar graphs. Each row is a separate evaluator.

| Panels | Edges | Pairs with correct flip / 547 | Groups / 152 | Gained | Lost | Groups / 68 |
|---|---|---:|---:|---:|---:|---:|
| Geometric | Geometric | 171 | 24 | 0 | 0 | 7 |
| Named | Geometric | 455 | 111 | 91 | 4 | 49 |
| Geometric | Index | 131 | 17 | 0 | 7 | 5 |
| Named | Index | 392 | 81 | 64 | 7 | 36 |

For these edits all recovered groups also had correct flips. Gains and losses compare each row with the first. Of the 64 edits present only under the fully named map in [S467](edited-join-transfer-results.md), changing the panel assignment alone recovered 62. None could be recovered by changing only the edge assignment. Two needed both changes. All 31 such edits on unfamiliar graphs were recovered by changing only the panel assignment. Across 164 edits that changed a declared ratio the corresponding split was 68, zero and two out of 70.

## What happens to contour agreement?

For each edit, average centroid-aligned Chamfer distance over the distinct affected reference panels. Compare the two assignments only when both cover all these panels. Eighteen of 152 edits lack a geometric assignment for at least one affected panel and 28 lack a named assignment, with overlap. Across the 120 comparable edits, mean costs are 22.22 mm for geometric and 22.65 mm for named. Five increase by over 3 mm. This descriptive threshold concerns panel shape. The independent seam test applies its tolerance to sewing lengths.

Within the 62 recoveries from changing panel assignment alone, three lack a geometric counterpart. Across the remaining 59, mean Chamfer increases from 22.02 to 22.50 mm. Four increase by over 3 mm. These are local costs within a global assignment. Repeated changes to a garment contribute multiple observations.

## Decision

The panel result passes the predeclared criterion of at least 32 recoveries and more than edge indexing. Prioritize how generated outlines preserve the identity of the panel they are intended to depict. The higher counts use reference panel names. They cannot resolve whether the model drew a different cut, whether two similar pieces exchanged identities, or whether a join is physically correct. The original geometric evaluation remains unchanged. The CSV label `physical` refers to measured arc ratios in a digital pattern. No cloth was tested.

## Reproduction

Use the [S464 inputs](query-gather-response-results.md#reproduction), [Coupled archives](corner-requests-results.md) and [S450 replay function](repeated-presence-results.md#reproduction). The eight-design pilot and its replay precede the 111-design run and replay.

```bash
run_stage experiments.structure.edit_map_crossing "$ROOT" "$PAIRED" "$REFS" "$SRC"
python -B -m pytest -p no:cacheprovider -q tests/test_edit_map_crossing.py tests/test_edit_map_tables.py
python -B paper/plot_edit_scope.py
```

Protocol 38a45365, implementation 09a0739a, tables 18a43574. Full output digest `3b62ee3d5c4990dfe940ca4bbcb2e3b81d2644eacf7325e842e38f0e8bcd1210`.
