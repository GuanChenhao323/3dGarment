# Replaying the supplied-plan diagnostic

Use the environment and frozen archives of the [corner experiment](corner-requests-replay.md), including its full Coupled fit and the S272 score archive. The latter has SHA-256 `839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4`. The S274 generator and scorer are at `5c1304ce`, and the S275 diagnostic is at `afab6066`. The latter revision contains both. Use an isolated output namespace with those source archives for a new run. Use `--published` and `--published --full` only when rechecking existing receipts.

```bash
export PYTHONHASHSEED=264
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_realization "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_realization "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_realization "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --full
sha256sum "$star/novel_realization"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_panel_slots "$star" "$paired" "$refs" "$(sha256sum "$star/novel_realization/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_panel_slots "$star" "$paired" "$refs" "$(sha256sum "$star/novel_realization/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_panel_slots "$star" "$paired" "$refs" "$(sha256sum "$star/novel_realization/all/done.json"|cut -d' ' -f1)" --full
sha256sum "$star/novel_panel_slots"/{first,all}/done.json
```

The second call in each block independently recomputes the pilot. A full call computes its own first eight again before visiting the remaining ranks. The first eight contain one unfamiliar panel graph. The seven familiar smoke tests have no weight in any table. The other 451 familiar ranks carry the archive link only. No early stopping depends on outcomes.

## Audit trail

* [Generation and scoring](../experiments/structure/novel_realization.py) removes reference lengths from the source format and checks anonymous action identity with zeroed requests. The source program supplies canonical panel order, edge counts, seam partners and orientations. A panel action stream and, for declaration arms, ordered relation codes are the only reference-derived arguments to the renderer. The image and frozen weights supply geometry. The reader uses the independent branch of `render_choice` with its receiver regressor. Its commands can differ from Height's even on identical addresses.
* The same Free drawing is reused for two solver calls. Late and Coupled can draw different starting shapes. Record every solver step. Independent matching fixes a correspondence before moving vertices and checks it again afterwards. A separate check measures the requested relation on each intended edge pair without remapping. This latter check uses neither independent assignment nor the full T2 criteria.
* [Accounting](../experiments/structure/novel_realization_stats.py) retains paired changes with Coupled declarations as the first arm. Higher and lower refer to numerical values, so a higher cut failure count is adverse. Assign each design to the first failing check in table order. Multiple failures can coexist. A value of −1 in a fixed-address column indicates that the autonomous generator had no guaranteed target addresses.
* [Panel assignment](../experiments/structure/novel_panel_slots.py) changes only the admissible panel pairs on the initial drawing. The same geometric edge matcher runs in every case. The `extra_um` column sums excess costs over designs, with each design first rounded to the nearest micrometre. The `over_2mm` column counts gains exceeding 2,000 µm after rounding. Cost is a sum over panels, unrelated to the solver's per-vertex motion bound.

All private action streams, source addresses, drawings, assignments, instructions and solution traces stay on the server. Only aggregate counts, mean errors and receipt digests are published.

## Reference calibration

From `437eb68c` with the completed S274 archive, run the [reference audit](../experiments/structure/novel_reference.py). It uses the reference data only after generation.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_reference "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_reference "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.novel_reference "$star" "$paired" "$refs" --full
sha256sum "$star/novel_reference"/{first,all}/done.json
```

| Study | First eight SHA-256 | Full archive SHA-256 |
|---|---|---|
| S274 | `075e337c608b22db456d3a58d1aed073a28cc46653a47a038aad66ce10ba1357` | `bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6` |
| S275 | `a174674e1935cadc7bcc4244511ed72d65751bcb4881f71504782ea15a38c70f` | `3da7bb7b28a30de75753df6d827ad4346a614237515d2cba35735587cdb1b3f5` |
| S276 | `87e077a45e1e54db4e7dc90179e0ffa66601db16f53e0705a28edf879cc19a6f` | `2916c104ee63c717338ce3f5174da11bee615926684faf00091714b1e2db6fc1` |
