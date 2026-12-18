# What does a closed seam establish in XPBD?

[Support comparison and intervention protocol](skirt-support-results.md) · [paired measurements](../reports/skirtclosure_checks.csv)

![Paired peak gap and intersection counts](../paper/skirt_support.svg)

A direct intervention on the two junctions reduced the maximum gap over **all** stitch pairs below 0.9 mm in every supported run. The largest single correction in each simulation was 5.905–13.352 mm. These corrections act on simulated positions only. The final peak gap can therefore respond strongly to mechanics even with the same rest drawing.

All eight runs retained nonlocal cloth intersections. The count decreased in three runs, increased in two and was unchanged in three. The reference on the mean body improved from 10.220 to 0.079 mm with 40 intersecting face pairs remaining. Two drawings on that body lost the solver's static flag (Original and Direct). Across the eight interventions, the 95th percentile of absolute edge strain ranged from 13.90% to 16.81%, with changes of less than 0.25 percentage points relative to Held. The final inside-vertex count and final mesh-body triangle intersections stayed at zero wherever measured. Neither variant passed the complete garment check in any cell.

The external support continues to act in every run. No observation establishes unassisted equilibrium, physical fit, or an improvement in the 2D instructions. Keep the original simulations, use the positional projection only as a diagnostic and evaluate the generated relations independently of sewing gap.

## Reproduction

Use the same private study directory, held-out development references and CPU environment as [the preceding experiment](role-capacity-results.md#reproduction). The body mesh remains on the server. On a fresh study after the preceding controls, run the following in order. On a completed study use only the four script names with their positional arguments and `--published` to check the sealed states and public tables. Omit the pilot switches in that case.

```bash
avatar="$HOME/GarmentCode/assets/bodies/mean_all.obj"
"${cpu[@]}" scripts/waist_motion_control.py "$star" "$paired" "$refs" "$avatar" --first
"${cpu[@]}" scripts/waist_motion_control.py "$star" "$paired" "$refs" "$avatar" --reference
"${cpu[@]}" scripts/waist_motion_control.py "$star" "$paired" "$refs" "$avatar"
"${cpu[@]}" scripts/localize_skirt_support.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_skirt_junctions.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/close_skirt_junctions.py "$star" "$paired" "$refs" "$avatar" --first
"${cpu[@]}" scripts/close_skirt_junctions.py "$star" "$paired" "$refs" "$avatar"
"${cpu[@]}" scripts/plot_skirt_support.py
git diff --exit-code -- paper/skirt_support.svg
```

The SHA-256 prefixes for the full support, localization, interface and closure manifests are `44733da1`, `64c488e8`, `63c68f1c` and `cba66b7f`. The simulation histories, sample identifiers and source data stay on the research server.
