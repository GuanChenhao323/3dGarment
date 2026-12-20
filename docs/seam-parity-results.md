# Seam reversal changes the mesh even when length checks pass

The [cycle test](seam-parity.md) cannot be a hard acceptance requirement for the current archive. It flags 159 of the 500 generated graphs and 154 references, with 132 conflicts shared. The disk model and the archived directions disagree frequently. The result does not identify which side is wrong.

![Seven-way construction ceiling and the effect of reversing endpoint correspondence](../paper/contour_menu.svg)

## Archived directions and candidate controls

The [same-image vote](panel-vote-results.md) has 183 complete initial assignments, of which 119 pass cutting and seam checks. Of those, 94 also recover the program and satisfy the predicted instructions. The tests below compare reversal flags on those exact assignments. Each row retains the original edge pairs.

| Subset | Seams | Predicted discrepancies | Drawings affected | Affected detected by cycles | Unaffected flagged | Placement discrepancies | Always reverse discrepancies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Complete | 3,423 | 12 | 6 | 5 | 4 | 19 | 1,138 |
| Clean | 2,192 | 8 | 3 | 2 | 2 | 15 | 697 |
| Clean with both program checks | 1,682 | 8 | 3 | 2 | 2 | 15 | 539 |

All predicted panels needed by the endpoint proximity control had placements. On 183 complete drawings the control removed two discrepancies and introduced nine. For one of the three affected simultaneous successes, changing signs on two panels accounts for the difference. The other two have inconsistent differences around cycles. Reference conflicts also occur in four of the 94, so the observed failures cannot justify enforcing cycle consistency. [Cycle counts](../reports/seam_parity.csv) · [Controls](../reports/seam_flip_controls.csv)

## Controlled intervention on the rest mesh

For each of the three affected simultaneous successes, keep the initial drawing and reverse only the seam flags disagreeing with the archive. This requires reference access and serves only as a diagnostic. Triangulate both versions with the existing Triangle backend and 25 mm target edge length. Check the full face and vertex arrays for equality. All three pairs reproduced the same 13,978 vertices and 25,731 triangles in total. Among 860 seam sample pairs, the eight affected seams contained 59 pairs. Reversal changed 56, including all 16 endpoint pairs. Three middle pairs were unchanged. Counts are sampled connections and can share a vertex at a corner. No draping was run. [Mesh totals](../reports/seam_mesh_change.csv)

The [source audit](native-flip-audit.md) investigates the reference convention. The [opt-in reader](../sewable_native/__init__.py) accepts the two native GarmentCode stitch record types, including right_wrong. It preserves the original index and adjusts orientation when exactly one panel is reversed during winding normalization. It rejects other third fields, repeated edges and invalid addresses. Existing data loaders and reserved scores are untouched. The [synthetic integration test](../tests/test_native_seams.py) compares endpoints on triangulated rectangles to the upstream BoxMesh stitch parser and sample range swap under all four combinations of panel winding. It uses synthetic edge ranges in the upstream parser. This verifies endpoint direction and retention of seam records, without claiming equivalence of the two meshing implementations.

Use `from sewable_native import load_native_seams` for the optional reader. This replaces the earlier import from `sewable.core.native_seams`. Keeping the reader in a separate package preserves both frozen source trees used by [E1](reserved-e1.md). The package is included by the existing `sewable*` discovery rule.

```bash
for flag in --first "" --published; do
    python -B scripts/audit_seam_parity.py "$star" "$paired" "$refs" $flag
done
python -B -m pytest -q -p no:cacheprovider tests/test_{seam_parity,native_seams}.py
python -B scripts/plot_contour_menu.py
```
