# Replaying the independently drawn height studies

Use the research checkout with the sealed S243, Regional, Joint, Typed and Free archives intact. Run on the original server. The shell block in [the common replay](sewn-spacing-replay.md) sets the paths and environment. Stop after defining `vectors`. Keep the shared data read-only. The new files live below `$star` in the private home directory. Only aggregate tables belong in the repository.

## Independent verification check

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_train_height_controls.py tests/test_predict_height_controls.py tests/test_grade_height_controls.py tests/test_draw_supervision.py tests/test_grade_supervision.py tests/test_height_pipeline.py tests/test_draw_height_programs.py tests/test_grade_height_programs.py --tb=short
```

The synthetic test passes two panels through the production projection, mapping and grading functions. Their 100 and 110 mm edges already obey the prescribed 1.1 gathering ratio. Forcing equal lengths satisfies that request and invalidates the reference join. Swapping the donor in the predicted instruction also passes its own check and fails verification. In either case a self-consistency check alone accepts the wrong construction.

## S245. Compare spatial readers

Follow the [drawing protocol](height-drawings.md). For a fresh run, draw the first eight images, require exact replay and then draw all 500. Grade only after the final archive exists.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_programs "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_programs "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_height_programs "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_programs "$star" "$paired" "$refs" "$(sha256sum "$star/draw_height_programs/all/done.json" |cut -d' ' -f1)"
```

## S246. Compare supervision

Follow the [control protocol](height-supervision.md). Fit the pilot, then the three controls with the original epoch order. Decode all structural outputs before using references. The final grading stage requires the independent S245 archive as well as the S246 structure scores.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_height_controls "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_height_controls "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_controls "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/supervision_fit/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_controls "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/supervision_fit/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_height_controls "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/supervision_fit/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_controls "$star" "$paired" "$refs" "$(sha256sum "$star/supervision_draw/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_supervision "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/supervision_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/draw_height_programs/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_supervision "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/supervision_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/draw_height_programs/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_supervision "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$(sha256sum "$star/supervision_draw/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/draw_height_programs/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_supervision "$star" "$paired" "$refs" "$(sha256sum "$star/draw_supervision/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/supervision_grade/all/done.json" |cut -d' ' -f1)" "$(sha256sum "$star/grade_height_programs/all/done.json" |cut -d' ' -f1)"
```

## Checking a run

The commands above assume fresh study outputs. For an existing sealed drawing, prediction or grade, append `--published` to its command to recompute the rows and check them against the archive. Keep `--full` for the 500-image drawing and prediction stages. The fit command checks and reuses existing checkpoints, so it does not measure variability across fresh fits. Confirm the SHA-256 digests of parent archives before replay. The shell computes the digests of newly produced archives to bind each child to its exact inputs.

Keep signed structural order, complete named addresses, geometric correspondence and joint success separate. The geometric matcher can recover equivalent stitches after renaming. Raw drawings receive no instructions. Disregard their placeholder rule and self-check fields. Pairwise differences and confidence limits use parts per million. The table for the change in T2 separates layout, lookup with projection and image-specific instructions with projection. The paired totals add on each image. Interval endpoints need not add.

## Distinguishing plan changes from instruction changes

The [overlap audit](../experiments/structure/audit_height_overlap.py) uses only the completed drawing archives unless given the digest of a sealed grade. It compares Height with each control on the same image. Identical plans have the same complete action stream. An identical result also requires the same commands and projection. The command-only group holds the geometry fixed. Failure includes any missing drawing. The partition is descriptive, since the generators themselves determine which images have equal plans. The full comparison retains all 500 images.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_height_overlap "$star" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9
```

For S245 add `--grade` with the SHA-256 digest of `grade_height_programs/all/done.json` to count gains and losses. For S246 supply `--extra` with the digest of `draw_supervision/all/done.json` and use the grade digest from `grade_supervision/all/done.json`. The S246 comparisons use the operation lookup for Direct and Marginal and emitted operations for Shuffled.
