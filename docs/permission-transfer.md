# From accepted panel edits to assembly

We followed all 16 [additional approvals](edit-permission-results.md) over Separate and the four parent designs. This is a selected diagnostic of the additional changes, with no claim of population coverage. A parent can supply multiple edits. Panel shape, placement, stitches and operations come from the image generator and the frozen predicted Interval instructions. The transferred reference operations enter only the checks.

## Sewing lines and mesh boundaries

For each panel, compile the pattern, write a DXF, reread the closed layer 14 sewing line, check the file using an independent DXF reader and compare the pattern to the compiled geometry. Separately triangulate the original geometry with a 25 mm target and check the mesh. At the inherited stitch addresses, compute all directed seam residuals again using each converted set of lengths. Keep the procedural reference and the point predictions separate. Each temporary DXF is deleted as soon as it has been read.

| Cases | Seam checks per representation | Maximum on curves | Maximum after DXF | Maximum on mesh | Cases passing both |
|---|---:|---:|---:|---:|---:|
| 4 parents | 120 | 2.990 mm | 2.990 mm | 2.938 mm | 4 |
| 16 edits | 448 | 2.990 mm | 2.990 mm | 2.938 mm | 16 |

The [conversion audit](../reports/transfer_permissions.csv) found no new violation, invalid conversion or warning. All residuals passed at 3 mm under both the independent and predicted operations. The largest DXF residual left only 0.010 mm of margin. The DXF check tests the exported sewing lines. It does not recover a complete drafting program from the DXF.

## Dynamic check

Use the generated panel placements, a procedural body, the default cotton parameters, Warp on CPU, 25 mm triangulation and 240 frames with no early static stop. Keep the 300 s time limit per run. The simulation starts from the edited pattern and generated stitches, separately from the DXF conversion. It does not receive reference constraints. Rebuild and check the initial positions, triangle faces and rest coordinates against each saved trajectory. Count intersecting triangle pairs after excluding pairs sharing a vertex on the virtually sewn surface. Report parents separately and identify edits with final intersections whose parent had none. A completed trajectory can contain intersections.

## Reproduction

Use the private study root from the [distribution experiment](edit-permission-results.md) with single-thread numerical libraries. Run the pilot before the full group. The pilot trajectory is reused. The final command verifies saved positions and recomputes intersections.

```bash
cpu=(nice -n19 "$py" -B)
for job in transfer_permissions assemble_permissions
do
  "${cpu[@]}" "scripts/$job.py" "$root" --first
  "${cpu[@]}" "scripts/$job.py" "$root"
done
"${cpu[@]}" scripts/transfer_permissions.py "$root" --published
"${cpu[@]}" scripts/summarize_permission_assembly.py "$root"
```
