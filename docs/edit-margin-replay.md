# Replay the graph edit experiment

[Search and choice](edit-margin.md) · [Independent check](edit-margin-audit.md) · [Implementation](../experiments/structure/predict_edit_margin.py)

Use the archived inputs and [environment for S303](degree-count-results.md#reproduction) and the complete [S304 archives](degree-selection-results.md#reproduction). The generator checks all seven checkpoint hashes indirectly through the two training receipts and matches the Height logits between both groups. It uses the entire Height training vocabulary for the search. It restricts access to the other six models to picking a plan from each list. Indexing the mean of their pooled logits is equivalent to the mean log probability comparison since every candidate picks one alternative per key. Subtract the score of the common first plan before comparing. The earliest maximum is selected.

Run at f0cea476 or a revision preserving the hashed modules. Keep the three stages sequential. Each stage checks the private inputs and records one case at a time. The first invocation is the eight-image pilot. The next independently reproduces all eight. The third rechecks the pilot and expands to 500. To verify an existing full receipt, append `--published` to the full command. This repeats the full optimization for generation. A pilot alone never authorizes reference scoring. The checker verifies the correspondence of the sealed candidate and grade archives. It does not alter either one.

## CPU commands

The two small test files also run without private archives. Run with the repository root and scripts directory on PYTHONPATH in the research environment. The exhaustive example includes parallel options for a loop and changes in panel presence. The address test exercises reverse order, closing a nonfinal pending edge, repeated panel pairs, and operand errors.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider --tb=short tests/test_edit_margin.py tests/test_edit_margin_audit.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_edit_margin "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_edit_margin "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_edit_margin "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_edit_margin "$star" "$paired" "$refs" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_edit_margin "$star" "$paired" "$refs" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_edit_margin "$star" "$paired" "$refs" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_edit_margin "$star" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/edit_margin_grade/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_edit_margin "$star" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/edit_margin_grade/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_edit_margin "$star" "$(sha256sum "$star/edit_margin/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/edit_margin_grade/all/done.json" |cut -d' ' -f1)" --full
```

## Reading the outputs

The denominator of each table is the number of designs, including those receiving a short list. A row with the suffix `_list` reports separate existential matches for each metric. The first plan, the two chosen outputs, and the earlier seven-plan union have separate rows. The `missing` subset comprises the 26 unfamiliar designs on which none of the seven earlier plans matched the stitch count. The `extra` table counts hits outside those seven for the corresponding metric on each cohort. The pair columns use parts per million of the cohort.

In the work table `calls` counts calls to the constrained search routine. Each call can run multiple MILPs as it expands the cost cap. `edits` sums D across the lists. `counts` sums the number of distinct stitch counts per design. The audit calls a proposal a presence change if panel membership differs but every panel pair has exactly its original multiplicity. Other changes either retain the overall stitch total or change it. For an exclusive win, attribution uses the winning list's first correct proposal. Its loss for the other list is the same event.

The pilot receipt was `777179e70735b8351d2a4bf80f30677ae3f1c72d7a3e5df36448951618051a10`. On its 24 alternatives per method, Sum gave 10 presence-only changes, 4 link changes at the original total and 10 changes of total. Margin gave 0, 7 and 17. This describes a search intervention without using any reference scores.
