# Following the additional verified designs into assembly

This is a retrospective failure analysis. We selected the first development case for each of the three generated action strings among the 21 [additional passes](action-lookup.md) over Post. These designs were deliberately selected for two-dimensional gains. They cannot estimate an overall success rate. The first reference reproduces the 598 final nonadjacent intersections and 9.162 m drop in the earlier [assembly check](../reports/boundary_assembly_2.csv), so the observations should not be treated as independent validation.

Post and Separate start at the same independent closure. Edit increases the first predicted gathering ratio in sorted pair order by 5% on Separate. We verify that the reference agrees on direction, apply the same relative change to that reference ratio for scoring, and leave other requirements unchanged. The edit has its own 10 mm vertex motion allowance. We check the independent constraints on the original matched addresses. The [export branch](../scripts/trace_gain_assembly.py) reads back DXF sewing lines and runs external audits. The mesh and assembly branch takes the two-dimensional pattern directly and uses 25 mm paired boundary sampling. It does not ingest the DXF.

## Transfer from analytic curves

| Layout | Stitches | Post errors on curves / DXF / mesh | Separate errors | Edit errors |
|---|---:|---:|---:|---:|
| 1 | 24 | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| 2 | 14 | 2 / 2 / 3 | 0 / 0 / 1 | 0 / 0 / 1 |
| 3 | 40 | 2 / 4 / 5 | 0 / 0 / 3 | 0 / 0 / 3 |

All nine files and meshes passed the structural checks. The edited join itself stayed within 0.011 mm of its new target in the DXF and within 0.001 mm on the mesh. Other joins account for the residual mesh violations in the edited drawings. A file or mesh can be valid and still change which sewing tolerances hold. See [transfer counts](../reports/gain_assembly.csv).

## Assembly outcome

We ran the existing cotton XPBD setup on the CPU Warp backend with the procedural body, supplied placements, 240 frames, 60 fps and ten substeps per frame. The reference controls use the corresponding source layouts and their placements. Simulation uses the geometry and sewn vertex pairs. It does not apply the analytic ratio as a separate three-dimensional force.

| Layout | Post | Separate | Edit | Reference |
|---|---:|---:|---:|---:|
| 1 | 892 | 1,667 | 2,054 | 598 |
| 2 | 403 | 465 | 378 | 478 |
| 3 | 385 | 507 | 672 | 515 |

Entries count intersecting triangle pairs at frame 239 after excluding pairs touching at a virtually sewn vertex. Mesh sizes differ, so counts are descriptive. Every configuration starts with zero such pairs. All have positive counts by frame 40. None of the 12 trials converged in the allotted frames. In layout 1, Post dropped by 10.354 m on average while its mean seam gap ended at 0.128 mm. The reference dropped by 9.162 m. Small gaps alone do not establish a wearable result. This experiment provides no evidence for improved three-dimensional fit. Both placement and simulation need independent validation.

The [replay check](../scripts/check_gain_assembly.py) reconstructs the exact meshes from frozen solution steps. Reading back serialized pattern coordinates changed a triangulation in a preliminary check. The final pipeline checks the stored rest points, faces, initial positions and panel assignments element by element. The history is float32. Its last frame must equal the final array cast to float32. End-state contact uses the float64 final array. The [contact table](../reports/gain_contacts.csv) includes raw, nonadjacent and within-panel nonadjacent pair counts, body penetration counts, displacement and strain.

## Reproduction

Use the [lookup archives](action-lookup.md#reproduction). Assign Y a fresh home directory. The first job pilots one Post case, the second pilots the first layout. Raw DXF, numerical trajectories and case identifiers remain on the server.

```bash
set -e
run_both scripts/trace_gain_assembly.py "$H/draw" "$J/blind" "$H/grade" "$L/grade" "$Y/generated"
run_both scripts/check_gain_assembly.py "$PAIR" "$REF" "$H/draw" "$J/blind" "$H/grade" "$L/grade" "$Y/generated" "$Y/reference"
python -B -m pytest -q -p no:cacheprovider tests/test_gain_assembly.py
```
