# S340. Whole-design operation counts do not improve graph recovery

[Training design](design-inventory.md) · [Ordered check](design-inventory-ordered.md) · [Scores](../reports/design_inventory_scores.csv) · [Paired changes](../reports/design_inventory_pairs.csv) · [Gate](../reports/design_inventory_gate.csv)

All four single-image models had 2,035,164 parameters, identical initialization and the same 18 batch orders over 10,000 training designs with 301,662 joins. Local adds an auxiliary count error within each slot to the Joint loss. Inventory pools the residuals by degree or multiplicity before squaring. Program subdivides pair multiplicities by operation type. This last label refers to the S340 training objective, separate from the reserved 8B Program generator. No model received target counts at inference. All 500 plans compiled in each condition.

| Single reader | Graph | Signed order | Exact contour | Named programs | Graphs recovered among 116 misses | Graphs on unfamiliar 42 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 347 | 336 | 211 | 77 | 0 | 8 |
| Local | 340 | 326 | 203 | 79 | 2 | 8 |
| Inventory | 339 | 326 | 197 | 81 | 5 | 6 |
| Program | 336 | 326 | 201 | 79 | 4 | 6 |

Against Joint, Program gained 19 correct graphs and lost 30 (−2.20 percentage points, 95% contour interval −5.07 to +0.52). Against Inventory it gained 18 and lost 21. No new model recovered any of the 30 previously missing unfamiliar graphs. The prespecified gate failed. Retain Joint and stop varying this family of auxiliary count losses.

## Commands at the same addresses

For each generated plan, compare the predicted command refinement to the most frequent training refinement. The independent checker permits any single correspondence preserving signed sewing order. It then requires all operation types, donor directions and numerical tolerances together. The last column additionally requires placement of the free edges.

| Single reader | Lookup | Emitted | Gained | Lost | Emitted with exact contour |
|---|---:|---:|---:|---:|---:|
| Joint | 112 | 117 | 6 | 1 | 79 |
| Local | 110 | 118 | 8 | 0 | 80 |
| Inventory | 109 | 120 | 11 | 0 | 79 |
| Program | 111 | 119 | 8 | 0 | 78 |

Inventory improved by 11 on its own placements. Only two of its 120 passes occurred on the 111 unfamiliar contours. All four models scored zero on full signed programs for the 42 unfamiliar graphs. This descriptive comparison uses an advantageous correspondence and no coordinate checks. It cannot establish a gain in independent sewability or in generalization.

## Reproduction

Use the [S314 private input paths](boundary-energy-results.md#reproduction) and the sealed S335 graph grades. No new data acquisition is needed. Training code 26bc075f, inference 371b2d74 and published grading 0e1106f7. The 128-design fit has receipt prefix d70fa777 and the 10,000-design fit b5e3f0ae. The three checkpoints for Local, Inventory and Program start with 7fc5cee5973b, 449d9f2e92a3 and 6bdd6e80db52 respectively. The prediction stage checks the archived Joint addresses and emitted refinements using its original scores. Verify the stored tables with the final command.

```bash
python -m pytest -p no:cacheprovider -q --tb=short tests/test_inventory_loss.py
python -m experiments.structure.train_design_inventory "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
python -m experiments.structure.train_design_inventory "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
python -m experiments.structure.predict_design_inventory "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_inventory_fit/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.predict_design_inventory "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_inventory_fit/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.predict_design_inventory "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/design_inventory_fit/all/done.json"|cut -d' ' -f1)" --full
python -m experiments.structure.grade_inventory "$star" "$paired" "$refs" "$(sha256sum "$star/design_inventory_plans/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_inventory "$star" "$paired" "$refs" "$(sha256sum "$star/design_inventory_plans/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.grade_inventory "$star" "$paired" "$refs" "$(sha256sum "$star/design_inventory_plans/all/done.json"|cut -d' ' -f1)" --full
python -m experiments.structure.grade_inventory "$star" "$paired" "$refs" "$(sha256sum "$star/design_inventory_plans/all/done.json"|cut -d' ' -f1)" --full --published
```

For traceability, the initial private grading archive 493bbd21 used two table names already taken by another study. Publication stopped at the file guard. The new archive 39899179 uses distinct names for all three tables. All three are byte-identical to their initial counterparts. The earlier study is unchanged.
