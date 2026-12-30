# S372–373. Panel identity, pose and boundary recovery

[Rotation design](panel-rotation-transfer.md) · [Scores](../reports/rotation_scores.csv) · [Counts](../reports/rotation_groups.csv) · [Decision](../reports/rotation_gate.csv) · [Boundary comparison](boundary-transfer-strata.md) · [Strata](../reports/boundary_strata.csv) · [Within contours](../reports/boundary_within.csv)

## The assignment that fails first

On 500 development images, 336 Joint predictions admitted the target's signed sewing order. The initial Aligned-conditioned coordinates transferred every sewing pair by geometric matching on 195 of these. For each of the remaining 141, we asked if **any** signed correspondence could preserve the geometry matcher's panel assignments. On 120 the answer was no. On 21 the panel assignment could be retained but the geometry matcher's edge assignment failed. On the [78 cases with incorrect types or donor sides and incomplete geometric correspondence](command-error-classes-results.md), this split was 74 and four. A panel failure here is a failure to extend the independent assignment to the signed order. It does not identify which panel the designer intended.

## Rigid rotation

We used the lowest summed panel Chamfer cost under a signed correspondence as an auxiliary map. For each piece, we minimized the sum of squared differences between corresponding directed sewing chords. The fitted angle is the argument of the sum of dot products plus the imaginary unit times the sum of oriented cross products. With vanishing evidence the angle is zero. We rigidly rotated the original centered boundary and edge samples and reran both independent assignments. No command label determined the angle. Reference contours and ground-truth stitch connections supplied the map. A grain direction attached to the coordinate frame would also need attention in an actual pattern editor.

For radius R bounding every control point and arc, the L1 motion of a point under a rotation by θ is at most 2√2 R |sin(θ/2)|. We used this bound to cap the angle at 10 mm in the bounded arm. Of 2,685 panels, 949 angles were clipped and four original fitted angles exceeded 45 degrees.

| Initial panel pose | Panel assignment compatible with signed order | Both assignments signed | All seam pairs transferred | Gained | Lost | Matched seams / 7,830 | Transfers on the 78 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged |216|195|195|0|0|6,586|0|
| Fitted |212|192|193|8|10|6,570|3|
| Reverse |213|193|196|8|7|6,511|2|
| Bounded |215|195|195|6|6|6,575|2|

The transfer test only requires all unordered stitch pairs. It can pass even if cyclic order or flip is incorrect. The fitted rotation reduced transfers from twelve to ten among the 35 signed cases on unfamiliar contours and from two to one among seven on unfamiliar graphs. The three progression criteria failed. No learned orientation branch follows.

## Complete boundary or only sewn order?

A complete discrete boundary preserves unsewn edges, cyclic successor, partners and flip. It says nothing about the lengths or shapes of those edges. Each row below uses the same Aligned instructions at projection in all three coordinate arms. A and M share weights and take Aligned and mode instructions, respectively, when drawing. Free uses a separate coordinate model.

| Initial structure | Images | Complete transfer A / M / Free | A misses at panel / edge | Original joint A / M / Free |
|---|---:|---:|---:|---:|
| Complete boundary |211|132 / 127 / 131|77 / 2|74 / 73 / 59|
| Only sewn order |125|63 / 63 / 56|43 / 19|26 / 23 / 23|
| No signed match |164|4 / 4 / 4|outside diagnosis|2 / 2 / 0|

The 164 without signed matches did not receive rotations. The corresponding rotation and blocker fields in the table file are zero placeholders. Among the 122 complete signed instruction lists the A transfer rates were 74/82 and 27/40. Among the 119 type or donor failures they were 23/71 and 18/48. The latter comparison reverses the raw ordering. Neither result justifies a blanket claim that missing subdivisions explain program failures.

We recomputed the discrete target contours from the reference records and confirmed the archived partition of 325 groups. Only 13 had both levels of boundary recovery, covering 25 complete and 26 sewn-only cases. Equal weighting of these groups gave an advantage of 16.03 percentage points for complete boundaries under A. Five groups favored complete recovery, three favored sewn-only and five tied. Both M and Free showed a 17.95 point difference. With role failures alone only four groups contributed, and the difference under A was zero.

The shared structures are few and observed on different garments. We cannot isolate topology exposure from image difficulty, physical proportions or prediction quality. The registered result warrants checking whether supervision is even available under generated layouts. [SewFusion](https://arxiv.org/html/2609.23548v1) conditions geometry on generated discrete topology during its Panel-Forcing stage. Our [training-only test](generated-chord-support.md) asks whether an anonymous sewn edge still identifies one target chord when the boundary has changed.

## Reproduction

Use the [S371 environment](command-error-classes-results.md#reproduction) with the signed grade and S349 drawings retained. The rotation check uses the independent reference. The stratification reads only sealed outputs.

```bash
stages panel_rotation_transfer "$star" "$paired" "$refs"
run panel_rotation_transfer "$star" "$paired" "$refs" --full --published
stages boundary_transfer_strata "$star" "$(receipt panel_rotation_transfer)"
run boundary_transfer_strata "$star" "$(receipt panel_rotation_transfer)" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_panel_rotation_transfer.py tests/test_rotation_tables.py tests/test_boundary_transfer_strata.py tests/test_boundary_strata_tables.py
```

The rotation receipts start b2e0ccc5 and ea3284dc. The stratification receipts start 26ff587a and 620568c2.
