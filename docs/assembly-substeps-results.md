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

## Which crossings received a direct response?

[Decision rule](assembly-pair-contact.md) · [Isolated contact replay](../experiments/assembly/direct_response.py) · [Design votes](../reports/directvt_counts.csv) · [Pair counts](../reports/directvt_pairs.csv)

We reran the same six source patterns in both conditions. At the first affected substep we kept the original positions, start positions, inverse masses, spatial grid and lookup radius. For each pair already intersecting on entry to self-contact we replayed each face against the three opposite vertices, using the original vertex–triangle kernel. The node mask excluded unrelated vertices. Separate accumulators allowed us to test the effect of just these two queries on a copy of the positions. We verified the original trace through all position updates in the critical substep and the archived frames. An isolated correction says nothing about the validity of other contacts in that copy.

| Condition | Status at end of substep | Pairs on entry | Direct response | Separated by isolated response |
|---|---|---:|---:|---:|
| With body | Still intersecting | 9 | 5 | 1 |
| With body | Clear | 7 | 5 | 5 |
| Without body | Still intersecting | 7 | 3 | 0 |
| Without body | Clear | 5 | 4 | 4 |

No entry pair cleared and then reappeared. For the nine surviving pairs with the body, four had no direct response, four had a direct response that was insufficient even in isolation, and one cleared when the direct response acted alone. Each pair had at least one vertex receiving a vertex–triangle correction somewhere on the mesh. Thus counting contact activity at vertices would miss the distinction. Five other terminal pairs first appeared during the vertex–triangle correction and are outside this entry table.

On the five designs with surviving integration pairs, one had no direct responses on these pairs, two had them on all and two had mixed responses. Without the body the corresponding counts were two, two and one. Neither explanation met the three-design threshold. We retain the split. The discrete test cannot distinguish edge–edge impact from other reasons for missing a direct response. It does not justify changing a contact primitive across all patterns.

Use the same CPU environment as above. The fresh sequence uses the same flags as the substep study. After publication this command repeats the isolated probes, checks the original trajectories, and verifies the private and aggregate outputs.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_direct_response.py
"${cpu[@]}" experiments/assembly/direct_response.py "$val" "$addr" "$refs" "$star" --published
```

The [continuous contact check](crossing-update-results.md) separates first edge and vertex contacts within those updates.
