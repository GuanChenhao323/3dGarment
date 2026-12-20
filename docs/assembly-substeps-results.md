# When do the first intersections survive a complete substep?

[Decision rule](assembly-substeps.md) · [CPU trace](../experiments/assembly/trace_substeps.py) · [Design counts](../reports/subtrace_counts.csv) · [Last transitions](../reports/subtrace_stages.csv)

The [source controls](assembly-forces-results.md) used seven original patterns, one already intersecting at placement. We traced the six clear placements through the first substep ending with a nonlocal intersection. We checked every subsequent saved frame up to and including the first archived crossing against the original CPU coordinates. The first observed substep fell in an earlier frame on one run with a body and none without. Five designs retained the same classification across the two conditions.

| Condition | Before self-contact only | During self-contact only | Mixed | Pairs entering self-contact | Gone by substep end | Pairs at end |
|---|---:|---:|---:|---:|---:|---:|
| Sewing and body | 4 | 1 | 1 | 16 | 7 | 14 |
| Sewing alone | 5 | 1 | 0 | 12 | 5 | 12 |

With the body, nine terminal pairs on five designs last changed from clear to intersecting at integration. Another five on two designs did so at the vertex–triangle correction. The corresponding pair counts without the body were seven and five. No terminal pair last entered at the sewing correction itself. The earlier four-condition study showed that removing sewing prevented observed crossings. These results are compatible because earlier sewing projections influence the velocities used at the next integration.

The six designs are the units of evidence. Pairs can share geometry. These observations neither identify the first continuous impact nor establish that contact detection was absent. Four votes before self-contact warrant [testing the actual vertex–triangle response](assembly-pair-contact.md) on the surviving pairs. This is a simulator diagnostic on source patterns.

## Replay

Use the [assembly paths](assembly-forces-results.md#reproduction) and the CPU environment in the research checkout. A fresh experiment uses `--first` followed by a run with no flag. The published check reruns the instrumented simulations and compares the private traces and aggregates. The inputs and traces stay on the research host.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_assembly_substeps.py
"${cpu[@]}" experiments/assembly/trace_substeps.py "$val" "$addr" "$refs" "$star" --published
```
