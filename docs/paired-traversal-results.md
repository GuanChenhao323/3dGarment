# Partial stitching context helps when complete patterns differ, but does not beat the named vote on roles

[Design and stitch counts](../reports/pairwalk_counts.csv) · [Paired outcomes](../reports/pairwalk_pairs.csv) · [Fallbacks and errors](../reports/pairwalk_levels.csv) · [Decision](../reports/pairwalk_gate.csv)

This diagnostic supplied the correct edge cycles, partners and flips on 1,600 training designs held apart from the 6,400 used to fit each reader. The fit contained 193,305 joins and 1,681 distinct sewn orders after removing all free edges. The 1,600 queries had 48,506 joins, 657 order groups and 282 designs with unfamiliar orders. Those 282 are part of the 1,600. All queries returned a prediction. No development or reserved design entered this experiment.

| Reader | All types / 1,600 | All directed roles | All commands within 3 mm | Unfamiliar roles / 282 | Unfamiliar commands / 282 |
|---|---:|---:|---:|---:|---:|
| Named addresses | 710 | 680 | 343 | 55 | 15 |
| Rooted component with existing fallbacks | 677 | 607 | 356 | 27 | 14 |
| Gap, whole or four endpoints only (Ends) | 632 | 583 | 348 | 9 | 6 |
| Gap, including intermediate prefixes | 664 | 618 | 357 | 42 | 14 |
| Exact free-edge counts | 686 | 620 | 353 | 38 | 14 |
| Ignore all free intervals | 630 | 585 | 359 | 41 | 15 |

Intermediate keys were used 12,802 times, including 12,528 on unfamiliar designs. Relative to Ends, Gap gained 37 complete role assignments and lost two. On unfamiliar orders it gained 35 and lost two, +11.70 percentage points (95% order-group bootstrap interval +7.69 to +15.90). On this subset it also gained 25 and lost ten relative to Rooted. Named was stronger on the observed totals. Gap gained 15 and lost 28 against Named on unfamiliar orders and gained 133 and lost 195 across the full set. The overall paired difference was −3.88 points [−9.54, +1.74]. This does not establish a population difference.

Of the 6,760 incorrect directed choices with Gap, 4,522 had the right class at the chosen key but lost the vote. Another 2,037 had it at another usable level only. Twenty lacked it at all matched levels, 170 defaulted after orientation ties and eleven defaulted after missing keys. These categories count joins and do not constitute a predictor. Gap gained 63 entire numerical programs over Named and lost 49, +0.88 points [−1.97, +4.37]. We do not transfer this role predictor to generated drawings. The [fixed-role follow-up](traversal-values.md) tests whether any advantage comes from numerical values on the same joins.

## What the traversal preserves

[Registered comparison](paired-traversal.md) · [Indexed reader](../experiments/structure/paired_walk.py) · [Independent scoring](../experiments/structure/evaluate_walk.py) · [Tests](../tests/test_paired_walk.py)

Choose an ordered pair of starting endpoints. Traverse successor, predecessor and partner at each endpoint in this order. A vertex in this traversal represents an edge used for sewing. Number endpoints and panels when first discovered. At the start, only the two endpoints have numbers. If a relabeling preserves the directed cyclic order, partners, flips and the selected gap descriptor, every transition from an already visited endpoint goes to the corresponding existing number or introduces the next number on both sides. Induction therefore gives identical records after any number of visits. The full record includes every reachable endpoint because all three transitions are followed. A prefix can agree even if the rest of the garment differs.

Swapping the starting sides exchanges the two records. For unequal records canonical orientation reverses with that exchange, so a predicted donor follows the original physical side. On equal records that prefix cannot choose a donor equivariantly by itself. We skip ties and default to equality if no usable key remains. The default can miss a real gather. The argument does not identify a directed cycle with its reversal. The Gap descriptor is invariant to splitting a free edge into consecutive free edges because only the presence of the interval is recorded. Count retains its subdivision. Bare discards even the interval's presence.

The table uses 256-bit fingerprints of the ordered records for indexing. The symmetry argument concerns the records. A vote is over the five classes of equality and the two directed forms each of ease and gathering. The amount is the median in log multiplier among training occurrences of the selected class. The predictor receives the supplied edge slots and directed stitches stripped of values, coordinates and labels. Named also uses the original slot names. No model repairs or predicts the input structure here.

## Reproduction

Use the private paired training streams from the [image comparison](paired8-results.md). The input manifests are verified before use. The query stream uses geometry records stripped to a shell. The scorer checks design identity and exact shell equality against the corresponding program record before using the receiver length. The same three-millimetre test applies to a gather multiplier and to the upper limit of an ease interval. A correct role requires the type and the long side. The diagnostic uses the ordered pairs as supplied and does not give credit for changing the correspondence.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
cpu=(nice -n19 "$HOME/venvs/sewable/bin/python" -B)
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_paired_walk.py tests/test_evaluate_walk.py
cmd=("${cpu[@]}" experiments/structure/evaluate_walk.py "$paired" "$star")
```

On a fresh run, use the pilot commands followed by the full run. Keep artifacts under the private study directory.

```bash
"${cmd[@]}" predict --first
"${cmd[@]}" grade --first
"${cmd[@]}" predict
"${cmd[@]}" grade
```

On a completed run, use the environment above with the commands below to rebuild the training lookup, check each prediction, rescore and compare the committed aggregates byte for byte.

```bash
"${cmd[@]}" predict --published
"${cmd[@]}" grade --published
```

## What changed when only numerical values moved?

[Fixed-role protocol](traversal-values.md) · [Exchange](../experiments/structure/cross_values.py) · [Counts](../reports/valuewalk_counts.csv) · [Paired changes](../reports/valuewalk_pairs.csv) · [Exclusive successes](../reports/valuewalk_split.csv) · [Decision](../reports/valuewalk_gate.csv)

The two readers agreed on every role on 688 patterns. On those, Named and Gap recovered 297 and 298 full programs. On the 912 with at least one differing role the counts were 46 and 59. Of 63 full successes found only by Gap, four had complete role agreement. Of 49 found only by Named, three had complete agreement. The other 105 exclusive successes necessarily involved an incorrect role in the losing reader. This does not rule out simultaneous numerical errors.

Keeping the Named roles, we replaced the requested amount wherever Gap proposed the same operation and donor. This changed 7,431 requests on 978 designs. The identical 343 total masked four gains and four losses, a paired difference of 0.00 percentage points (95% order-group interval −0.30 to +0.30). All four gains and three of the losses were on designs with complete role agreement. One further loss occurred on an unfamiliar order with disagreement elsewhere. Reversing the exchange gave 356 against Gap's 357, five gains and six losses. Under Named, replacing ease alone gained two and lost one. Replacing gather alone gained two and lost three. No separate replication is warranted under the stated criterion.

Using the environment above, run the two pilot phases before the full phases. To replay an existing study run only the two commands in the last loop. The original roles are checked by address. The independent scoring script recomputes both original decisions' results and the four hybrids.

```bash
swap=("${cpu[@]}" experiments/structure/cross_values.py "$paired" "$star")
for stage in predict grade; do "${swap[@]}" "$stage" --first; done
for stage in predict grade; do "${swap[@]}" "$stage"; done
for stage in predict grade; do "${swap[@]}" "$stage" --published; done
```
