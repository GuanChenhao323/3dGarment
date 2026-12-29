# S255. Four sources suffice for every supported program with one scale per bundle

[Protocol](local-parent-support.md) · [Program and witness reconstruction](../experiments/structure/local_parent_programs.py) · [Full counts](../reports/parent_support.csv) · [New graphs](../reports/parent_novel.csv) · [Decision](../reports/parent_gate.csv)

The 42 new graphs have no training counterpart even under panel renaming. We required the original names, starts, free slots, partners and flips. Under this stricter comparison the three horizontal cuts from [S254](height-composition-results.md) can reproduce nine layouts. Exchanging whole local decisions between two training garments without requiring a horizontal cut can reproduce 31. No reference labels were predicted here. The reference chose the decisions and assessed their simultaneous compatibility.

| Requirement on 42 designs | Any one cut | Reciprocal pair | Exactly 2 sources needed | Exactly 3 | At least 4 | Any number |
|---|---:|---:|---:|---:|---:|---:|
| Layout | 9 | 31 | 31 | 8 | 1 | 40 |
| Correct type and donor | 5 | 17 | 17 | 15 | 4 | 36 |
| Training occurrence amounts | 1 | 3 | 3 | 3 | 18 | 24 |
| Class median amounts | 1 | 2 | 2 | 0 | 1 | 3 |
| One adjustable scale per bundle | 4 | 14 | 14 | 13 | 2 | 29 |

The final four columns describe minimum positive source counts. Each endpoint can choose its own parents. Extra source decisions can be discarded. For the first two columns every unused choice must go to a second legal garment. Among all 500 designs, every case supportable by at most two positive sources also had a valid reciprocal pair for each endpoint. This is an empirical equality of support, not a proof that a particular pair always works. In particular, on new graphs the shared-scale case gains 15 designs by permitting additional sources. The 13 requiring three and two requiring four account for all 15.

With arbitrary sources the corresponding numbers on 500 were 495 layouts, 486 directional programs, 407 copied programs, 171 median programs and 459 adjustable programs. Each copied program uses complete vectors from the individual training examples. Median and adjustable amounts use training-wide statistics per class, even when few examples supply the layout and roles. The adjustable setting allows the reference to choose one continuous value in the observed range per varying bundle. This is a capacity result. The representation can require seven sources for copying, but no supported case needed more than four with adjustable scales. The earlier identity results were reproduced case by case for layouts, roles and medians.

## Exact search and checks

For each positive panel or seam decision build a bit set of eligible training IDs. To minimize the number of parents, remove duplicate requirements and any superset of another requirement. Hitting a smaller set already hits its superset. Branch on the smallest remaining set, partition its parents by the remaining uncovered requirements and skip alternatives leaving a superset of an already tested remainder. Cache completed subproblems. For a reciprocal exchange, the first parent can be taken from the smallest set by symmetry. Intersect the remaining requirements for the second parent and exclude any second row sharing an extra occupied key. Recompile both products. For a fixed spatial cut intersect the requirements on either side, including absences.

The [search tests](../tests/test_parent_cover.py) compare against exhaustive enumeration on 350 small random instances. Every returned target program is compiled back into the original stream, including reversed storage of a pair, and checked by the independent identity matcher. Complementary products must compile. We retained training indices, assignments and exact emitted operations privately. Pilot receipt `c4ba4cce552b9a15`, full receipt `871f35b090f0c2fb`. The [decision](../reports/parent_gate.csv) supports a blind four-source test. The main uncertainty is whether useful combinations can be selected from an image.

## Reproduction

Use the [private S245 environment](height-study-replay.md), S254 receipts and original typed vocabulary archive. After publishing the tables use `--full --published` on the final command to verify every output.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_parent_cover.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.local_parent_support "$data" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.local_parent_support "$data" "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.local_parent_support "$data" "$star" "$paired" "$refs" --full
```
