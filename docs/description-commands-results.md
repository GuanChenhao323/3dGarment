# S344. Description changes at fixed generated stitches

[Design](description-commands.md) · [Counts](../reports/description_command_scores.csv) · [Paired comparisons](../reports/description_command_pairs.csv) · [Decision](../reports/description_command_gate.csv)

We kept all 500 [Joint](boundary-to-geometry-results.md) plans, their initial Free drawings and the same stitch indices. The two [new text readers](description-programs.md) scored only refinements of those selected bundles. After sealing predictions we recomputed the geometry-based transfer. Both original controls reproduced their archived command counts per garment. Only 191 garments had complete correspondence. All other cases counted as failures for complete programs.

| Instructions | Full /500 | Full /337 with text | Equal /8,110 | Ease /756 | Gather /1,229 |
|---|---:|---:|---:|---:|---:|
| Aligned |100|62|7,932|460|235|
| Silent |97|59|7,929|460|233|
| Shift |100|62|7,942|463|232|
| Shuffled training |99|62|7,932|452|228|
| Joint |99|63|7,926|475|245|
| Training mode |95|60|7,870|396|215|

Restoring the description changed 397 issued commands on 121 designs. It added five net hits across 10,095 matched stitches and gained three complete programs with no losses (+0.60 percentage points, 95% contour interval 0 to +1.48). Compared with Shift, Aligned gained two complete programs and lost two. Compared with Joint, it gained five and lost four (+0.20 points, −0.87 to +1.17). Restricting to the 337 described inputs reverses this last one-design advantage. The 163 without text allow the fitted readers to differ but give identical predictions across the three fixed-weight conditions.

On 111 unfamiliar contours Aligned, Silent and Joint each recovered five programs. Only one of 42 unfamiliar graphs had complete correspondence. Aligned, Silent and Shift all passed on that same design. This opportunity survives removal of the description. The conditional reader fails the registered threshold. None of these outcomes includes execution or independent verification of a new projection.

## Reproduction

Use the [S314 private paths](boundary-energy-results.md#reproduction), the sealed S342 grade and the [earlier filtered description cache](amount-text.md#replay) as `words`. The two required receipts start with b6cc8155 and dbff8d55. Keep all inputs, fitted weights, mappings and per-design records in private storage. Keep the same deterministic one-thread CPU environment. Train the two-epoch pilot before the 18-epoch fits. For prediction and grading, run each command without flags, followed by `--published`, `--full` and then `--full --published` on the sealed archive. Also require the original S329 archives d2c524d9 and c9ef49ca. Use the S343 final weights c6e9ebbb and dabc6a63 from fit c260313b. Code 9afa8960 generated 376b6846 and scored cdfe1f7b.

```bash
python -m experiments.structure.predict_description_commands "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$words" "$(sha256sum "$star/description_program_fit/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_description_commands "$star" "$paired" "$refs" "$(sha256sum "$star/description_commands/all/done.json"|cut -d' ' -f1)"
```
