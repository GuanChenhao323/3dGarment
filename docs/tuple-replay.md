# Replaying the four-planner diagnostics

Use the [S286–288 setup](incident-replay.md) and the frozen [S272 weights](corner-requests-replay.md). All commands run in the private research checkout with a single CPU thread and PYTHONHASHSEED=264. The root must contain the sealed parent receipts and case files. Use a fresh study namespace for new results. To verify existing records, append `--published` to the first and full commands. The first eight cases must finish before the full pass. No reserved examples or additional data downloads are needed.

## S289 and S290

Run the following commands in order. The source commits are 261703bc for the unrestricted comparison and 8f810948 for signed order. Each stage verifies its parent digests. Only aggregate CSVs are distributed.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_reach "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_reach "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_reach "$star" "$paired" "$refs" --full
sha256sum "$star/tuple_reach"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_signed "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_signed "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_signed "$star" "$paired" "$refs" --full
sha256sum "$star/tuple_signed"/{first,all}/done.json
```

| Study | First eight SHA-256 | Full SHA-256 |
|---|---|---|
| S289 | `98e6579f151b5e86570d8d87d0a22331d41bf24fae1e150e072dd827f20b833b` | `642fc46a9c4e8ff778f6d3c9c6f287b1e715a661256546b0924165abb3064165` |
| S290 | `1647dbd7e63c8d61c3270032cecc083a241dda4758f7357dae29e18f280c4fe6` | `0ef1bffd2495e80b9ba0a3494e78ba44235095ea243edf72506400e39d544f4c` |

For S289 the participating graph disregards isolated panels. The incidence test includes them. The ordered-plan-with-program column tests two properties of the same plan, possibly on different maps. S290 requires a single signed map satisfying the entire criterion. Its edit totals condition on signed availability. The coverage columns keep the original denominators. All union columns allow selection using the reference.

Regenerate the coverage and interval plot using `python -B -m experiments.structure.plot_tuple_reach`. The left scale counts designs and the right scale counts seams.

## S291 and S292

The allocation study uses 03821927 and the trace uses 1ebe34fa. The latter revision supports both. In addition to the archives above the trace uses the [S274 archive](novel-realization-replay.md). The preliminary trace at 88cdce9e overwrote the reference label with the count of type errors in one output table. Use only the corrected `tuple_trace_v2` receipt. The new label column is `reference`. The stage and held-geometry counts did not change.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_allocation "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_allocation "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_allocation "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs" --full
sha256sum "$star/tuple_allocation"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_trace "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_trace "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.tuple_trace "$star" "$paired" "$refs" --full
sha256sum "$star/tuple_trace_v2"/{first,all}/done.json
```

| Study | First eight SHA-256 | Full SHA-256 |
|---|---|---|
| S291 | `a923c94e54bf4eb38523b668ab93dc53270154a688014a143fd926ea52f7ddee` | `36022f1e1b7a789e2436b27dce4d4d2920fec558723591c587ef9c39b6caaa3b` |
| S292 | `9021e5ddbd1d3d5bec0ffe3ef5026d480228fe17117c09b2c81d036bad49e4c5` | `bac9982c3f9b0392339b91e0ddfe0ec3cf6585cd466b084253b72868d5193ad7` |

Each pass verifies all 500 case bindings. Only the pilot and the 42 unfamiliar graphs require extended drawing evaluation. In tuple_allocation.csv, iou_ppm and f1_ppm are **sums** of per-design parts per million. Divide by 42 million for an autonomous planner mean. Conditional transfer means divide by eligible times one million. For the union each metric takes its own maximum, so a failure count there means any proposal failed. Use the individual planners for comparing failures. The trace counts whole designs in tuple_trace.csv and counts passing planner/design pairs in its other two tables.
