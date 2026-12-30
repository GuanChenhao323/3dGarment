# S329. Sixteen additional discrete contours yielded three more joint passes

[Plan](boundary-to-geometry.md) · [All scores](../reports/boundary_geometry_scores.csv) · [Paired differences](../reports/boundary_geometry_pairs.csv) · [Changes by contour](../reports/boundary_geometry_changes.csv) · [Decision](../reports/boundary_geometry_gate.csv)

The [S314 Joint planner](boundary-energy-results.md) and Height used the same frozen Free coordinate model. We compared each planner with the [same learned global count head](learn-command-totals-results.md) and its own local allocation of operations, following the same generated stitch addresses through a 10 mm L1 projection. All 500 paired development images remain in each condition. The planners gave identical action sequences on 276 designs. Reusing identical solutions left 1,031 new projections. No count fallback, generation rejection or solver failure occurred.

| Planner and command | Complete | Full rules | T2 | Complete T2 | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Height Aligned | 189 | 99 | 111 | 88 | 83 | 79 | 72 | .744825 | .772244 |
| Joint raw | 191 | — | 0 | 0 | 0 | — | 81 | .747301 | .766700 |
| Joint equality | 191 | 41 | 99 | 72 | 69 | 36 | 78 | .742684 | .771966 |
| Joint mode | 191 | 95 | 110 | 91 | 88 | 76 | 74 | .744278 | .766453 |
| Joint emitted | 191 | 99 | 112 | 91 | 84 | 79 | 75 | .744549 | .767847 |
| Joint shift | 191 | 91 | 102 | 85 | 81 | 75 | 76 | .742493 | .766885 |
| Joint layout | 191 | 101 | 116 | 94 | 86 | 81 | 78 | .743863 | .770718 |
| Joint Aligned | 191 | 103 | 115 | 95 | 87 | 82 | 75 | .744822 | .769722 |

A joint pass requires a verified result, the complete correct program and satisfaction of the issued instructions. Raw has no issued instructions. Its program columns in the CSV have zero placeholders. Both planners' raw rows retain structural counts. The original S322 raw table used placeholders for those counts, so we checked them against the corresponding plans.

## Where the improvements occurred

Joint gained 30 exact discrete contours and lost 14 relative to Height. Of the 30 gains, seven gained complete transfer, four gained complete rules, three gained verification and two gained joint success. Neither arm had a unique joint success among the 181 designs where both recovered the discrete contour or the 14 where only Height did. Among the 275 where neither recovered it, Joint gained two joint passes and lost one. The independent geometric test can accept a design with different free-edge subdivision.

The primary comparison gained four and lost one joint pass (+0.60 percentage points, 95% contour interval −0.21 to +1.55 over 325 clusters). Complete T2 gained nine and lost two. Mean contour distance fell from 16.699 to 16.576 mm. Cut failures increased by three and stitch F1 fell by .002522, exceeding the .002 margin. The registration required a strictly positive lower bound and both safeguards. We retain the original system.

On the same Joint drawings, Aligned gained six joint passes without a loss against training mode (+1.20 points, +0.20 to +2.59). Verified gained five and lost six. Against Layout it gained only one joint pass (0.20 points, 0 to +0.61). Layout receives indirect image information through the generated plan and local decoder. The comparisons do not establish that direct visual count information explains all six gains.

On 111 unfamiliar contours, complete transfer rose from seven to ten, verified from zero to two and joint from zero to one. The sole joint pass occurred among the nested 42 unfamiliar graphs. Only one of these 42 had complete transfer for Joint. Layout and Shift also passed it jointly, and mode verified it without recovering the program. Stitch F1 on these graphs fell from .578739 to .534705. This is one example within the source corpus. It cannot establish coverage outside a component library.

## Reproduction

Use the [S324 paths](count-conditioned-drawings-results.md#reproduction) with [S314 plans](boundary-energy-results.md#reproduction), [S321 commands](learn-command-totals-results.md#reproduction) and [S322](count-transfer-results.md#reproduction). On fresh archives run the first two commands in order, each without flags, then with `--published`, `--full` and `--full --published`. For sealed records the last two commands check the fingerprints, inputs and reports without recomputing projections.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_boundary_geometry "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_boundary_geometry "$star" "$paired" "$refs" "$(sha256sum "$star/boundary_geometry/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_assignment_studies "$star" boundary c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_assignment_studies "$star" projected d2c524d9572a07b998d2e8c07093702bb3bae47f1c81189fb9fef5ab7d0ea284
```

Drawing code 0bdf9241, first 4539b527, full c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03. Original grading e822312b, first dc72952b, full 945c7287339becc93629e3df4c9514e9367f684b95911de87229146d14e95867. The original table generator included complete T2 twice in the metric list. All 33 repeated rows were byte-identical. Version 78662568 removed this duplicate and retained 378 unique paired rows. The original case data are unchanged. To reproduce the migration, use `--reuse` and then `--full --reuse` on the grading command with the original archive present. Both passes regenerate the pilot numerically. The full pass checks the frozen original code fingerprint, all input signatures and all 500 case hashes before recomputing the tables. Revised first 5482acfb, full d2c524d9572a07b998d2e8c07093702bb3bae47f1c81189fb9fef5ab7d0ea284.
