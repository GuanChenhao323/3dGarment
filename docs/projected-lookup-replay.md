# Replicating the projection and independent policy comparison

[Study design](projected-lookup.md) · [Project](../experiments/structure/project_lookup_closure.py) · [Grade](../experiments/structure/grade_lookup_closure.py)

Use the [CPU environment and directory variables](sewn-spacing-replay.md). Keep all image features, private case records and fitted models on the research server. Requires [S207](projected-localization-results.md), [S208](closure-lookup-replay.md) and [S209](gather-separation.md). The blind stage uses the original policies and their two-pass drawings. The scoring stage reads the reference rows only after all projected drawings have been saved.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_project_lookup_closure.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_lookup_closure "$star"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_lookup_closure.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_lookup_closure "$star" "$paired" "$refs" "$(sha256sum "$star/project_lookup_closure/all/done.json"|cut -d' ' -f1)"
```

For an existing run after publication, append `--published` to each module invocation. Projection reassembles stored solutions with the original drawing and instruction hashes. Grading recomputes the new independent scores, checks Predicted and Equal against a fresh evaluation on the first eight and compares the regenerated reports byte for byte. Interrupted runs without this option may resume from complete rows only under the identical source, protocol and parent receipts.

In the paired table each difference is Predicted minus the named control. Positive means more successes except for cut failures, where a positive difference indicates more damage. IoU and stitch F1 are averages in millionths. Differences use the underlying per-image scores before rounding. The discordance table is conditional on T2 disagreement between Predicted and Equal. Read the preservation column out of 33 and the recovery column out of 81. Neither is an estimate over all images.
