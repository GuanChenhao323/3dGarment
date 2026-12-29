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
