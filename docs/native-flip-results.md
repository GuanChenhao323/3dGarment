# Archived seam directions and regenerated program instructions disagree

**Every one of the 14,266 archived reversals in the 500-image development study is marked as coming from placement.** Recomputing the endpoint-proximity heuristic on the unrounded cached panels reproduced every bit. Re-encoding the archived panels reproduced every evaluation stitch list. In a separate replay, native GarmentCode assembly disagreed on 346 common seams across 155 designs and emitted 142 additional marked seams across 34 designs.

This is a provenance audit under the [recorded comparison](native-flip-audit.md). The original shared specification files were unavailable. We reran the program with the cached designs and body measurements. The replay provides a second convention for sensitivity analysis. It cannot establish the exact contents of the unavailable source files.

## What is preserved during comparison?

The historical [importer](../sewable/core/pattern.py) retains two-field records and normally uses the shorter sum of placed endpoint distances to choose direction. [Harvest](../sewable/harvest/reinstantiate.py) transfers intent to the stored pattern, retaining its direction. In GarmentCode d449629979028123a5c4dc9e732a2ec19b7fce31, BoxMesh.read_stitches and BoxMesh._swap_stitch_ranges in pygarment/meshgen/boxmeshgen.py instead reverse the first sample sequence except on records marked right_wrong. A change of traversal on exactly one panel during normalization toggles the relative bit. A third field therefore affects both inventory and direction.

The archived importer applied to regenerated records recovered the same panel names, edge counts, winding normalization and retained stitch addresses on all 500. Before filtering, 14,408 records were present. All additional records were marked right_wrong. The full native convention satisfies the panel cycle condition on all 500, as does its restriction to the 14,266 shared addresses. The archived flags fail on 154 designs. The cycle condition is necessary for the stated orientable disk model and cannot validate the semantic intent of a particular stitch.

| Reinstantiation group | Designs | Common seams | Reversals differing | Affected designs | Marked seams omitted | Designs with omissions | Archive conflicts |
|---|---:|---:|---:|---:|---:|---:|---:|
| All vertices within 0.5 mm | 371 | 9,111 | 135 | 61 | 90 | 22 | 60 |
| Same retained topology with greater or equal drift | 129 | 5,155 | 211 | 94 | 52 | 12 | 94 |
| All | 500 | 14,266 | 346 | 155 | 142 | 34 | 154 |

[Coverage](../reports/native_flip_coverage.csv) · [All replay strata](../reports/native_flip_audit.csv). The cached row counts files before replay exclusions. The matched row requires agreement of retained topology. They coincide here. Vertex agreement is checked on panels and does not require coincident curve interiors or placements.

## Interpreting the mesh intervention

We held the vote drawings and the [original assignments](seam-parity-results.md) fixed, changing only the comparator for the direction bit on common stitches. Among 183 complete assignments the vote disagreed on 12 seams in six designs under archived labels and 17 seams in nine under regenerated labels. One of these 183 also had four omitted records in replay, so the original complete designation cannot be transferred to the expanded inventory.

On the 94 simultaneous successes, disagreements numbered eight under either convention but affected three versus four designs. The three previously disputed cases all fell in the close replay group. Their 106 archived seam addresses contain 12 changed reference flags. The eight disagreements with archived labels became six with replay labels on these three. Since all variables are binary, seven of the original eight disagreements disappeared and five new ones arose. Thus the earlier mesh intervention demonstrates sensitivity to changing direction and does not identify eight model mistakes.

## Scope and replay

We retain frozen scores and archived loaders. For new imports only, the [optional native reader](../sewable_native/__init__.py) preserves the native seam indices and winding convention. A missing supervised edge must not silently acquire an equality label. Future data versions require a fresh program trace with operation provenance on those edges, explicit comparison with stored raw records and a new split receipt. Do not write over the reserved study.

Use `from sewable_native import load_native_seams` for the optional reader. This replaces the earlier import from `sewable.core.native_seams`. Keeping the reader in a separate package preserves both frozen source trees used by [E1](reserved-e1.md). The package is included by the existing `sewable*` discovery rule.

The script reads designated cached harvest files on the server. It verifies the GarmentCode revision and isolates each temporary body file in a private directory that is removed after that case. Use the same environment as [the construction study](contour-covariance-results.md#reproduction).

```bash
for flag in --first "" --published; do
    python -B scripts/audit_native_flip.py "$star" "$paired" "$refs" $flag
done
```
