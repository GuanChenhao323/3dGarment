# S248. How many command gains could a different correspondence uncover?

[Protocol](height-common-maps.md) · [Paired opportunities](../reports/height_map_opportunities.csv) · [Obstacles](../reports/height_map_obstacles.csv) · [Decision](../reports/height_map_gate.csv) · [Search](../experiments/structure/paired_assignment.py) · [Evaluation](../experiments/structure/height_common_maps.py)

## What is fixed

Height and lookup read the same image-generated drawing and issue one instruction per generated stitch. We keep both lists, both projections and the original references. For diagnosis we allow any bijection of participating panels and stitches preserving the panel multigraph. The two readers must use the same assignment within a comparison. This gives the evaluator access to more choices than the geometric matcher. No such choice enters prediction or replaces the registered score.

## Where the 282 net additional correct instructions occurred

| First obstacle | Images | Net correct instructions at named addresses | Height can recover all | Lookup can recover all |
|---|---:|---:|---:|---:|
| Stitch counts differ | 160 | +96 | 0 | 0 |
| Counts agree, participating multigraphs differ | 9 | +14 | 0 | 0 |
| Compatible graph, named correspondence incomplete | 176 | +81 | 44 | 40 |
| Complete named correspondence | 155 | +91 | 77 | 72 |
| All | 500 | +282 | 121 | 112 |

There were no missing starts. Of the 191 extra correct instructions on incomplete named correspondences, 110 came from drawings that could never match every stitch without changing the sewing plan. Another 81 came from drawings with a compatible graph. Some of those can recover the complete program under a different assignment. The totals count 23 isolated predicted panels and 38 isolated target panels. They do not participate in the multigraph test. Stitch count alone means the number of sewn edge pairs, irrespective of edge subdivision elsewhere.

## Paired witnesses

An entry counts images for which at least one assignment satisfies that column. In an exclusive column one reader must pass and the other must fail **on that assignment**. The lengths rows require each passing reader to meet its own instructions and the reference length test after its original projection. They omit cutting, T2 and geometric rematching. The first row bounds command recovery, and the second supplies necessary conditions for joint success on fixed outputs. Exclusive counts alone cannot bound differences in joint success after additional checks.

| Images | Requirements | Height | Lookup | Both | Height only | Lookup only |
|---:|---|---:|---:|---:|---:|---:|
| 500 | Commands | 121 | 112 | 111 | 10 | 1 |
| 500 | Commands and lengths | 93 | 85 | 85 | 8 | 0 |
| 111 | Commands | 7 | 4 | 4 | 3 | 0 |
| 111 | Commands and lengths | 2 | 0 | 0 | 2 | 0 |
| 42 | Commands | 0 | 0 | 0 | 0 | 0 |
| 42 | Commands and lengths | 0 | 0 | 0 | 0 | 0 |

Of the ten potential Height-only command wins, five were already present in the [named comparison](height-supervision-results.md#where-do-correct-instructions-accumulate). The other five each came from a different reference contour group. All five admit a common assignment where Height recovers all commands and meets the length checks while lookup fails command recovery. Two are in the 111 unfamiliar contours. This clears the four-group screen for a follow-up against the sealed geometric grades. There is no evidence here that all five are recoverable by moving vertices or that the current geometric matcher missed them.

On the 42 new panel graphs, 34 had a different number of stitches. Their partially matched lists accounted for 35 of the 45 net additional correct instructions. The other eight had compatible graphs but neither reader could recover a complete list under any allowed assignment. These are fixed programs from one fit. Changing correspondence alone cannot establish an advantage on this subset. Even before reference checking, neither reader met its own length tests on any of these 42.

## How the search works

Take a proposed stitch and a candidate reference stitch. The assignment specifies both endpoint images. Check the emitted and lookup instructions at exactly those endpoints, with the same receiver from the reference for the 3 mm numerical test. Two further bits require that the reader's complete delivered program passes its own length checks and that this stitch passes its transferred reference requirement on that reader's projection. A failed solve clears the length bits. Intersect these four bits over the assigned stitches.

For each query, require selected bits at every stitch. To find a win, also require the other reader to fail somewhere. Disallow pairs that miss a required bit. Give a feasible pair a reward of one if it defeats the other reader and zero otherwise. Within a self seam the endpoint ordering is a single shared choice. Choose a feasible ordering that maximizes this reward. A maximum-weight perfect assignment over each set of parallel stitches now gives the greatest number of defeated sites for that panel pairing. An exclusive win requires at least one. A simultaneous win instead requires both positive bits everywhere.

We use the [earlier reduction for repeated panels](program-relabeling-results.md#repeated-panels). A pendant panel has one neighbor, no self join and a neighbor with at least two distinct adjacency entries. Group these leaves by neighbor and stitch multiplicity, carrying their counts into the remaining panel graph. For each profile-preserving isomorphism of the remaining graph, assign each leaf group by the same maximum-weight matching, using the parallel-stitch optima as weights. Distinct groups and panel pairs share no stitch endpoints. Their optimal assignments therefore extend the core map independently. The canonical search enumerates all core maps and skips a query whenever its existing witness has a smaller core map.

Each saved witness lists the two ordered reference edges for every generated stitch. The checker replays the bijection, panel assignments and acceptance bits. The [unit tests](../tests/test_paired_assignment.py) independently enumerate stitch permutations and endpoint flips on small multigraphs. Different columns of the report may have different witnesses. In particular, a design can admit both a shared success and an exclusive success. The columns cannot be added as disjoint counts.

## Replay

Apply the [height study environment](height-study-replay.md). The search uses the sealed S245 proposals and S246 structural scores. It does not require the S245 geometric grades. The first eight cases check pilot repeatability. The full set is scored once and replayed in another interpreter with a different hash seed. For an existing full archive, only the last command with its environment setting is necessary.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_paired_assignment.py tests/test_height_common_maps.py --tb=short
export PYTHONHASHSEED=1212
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_common_maps "$star" "$paired" "$refs"
export PYTHONHASHSEED=1213
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_common_maps "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_common_maps "$star" "$paired" "$refs" --full
export PYTHONHASHSEED=1214
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_common_maps "$star" "$paired" "$refs" --full --published
```

## Equivalent correspondences

The initial archive `height_common_maps` had receipts `4723adede4df7c3c` and `c718e5730f91b550`. Its first-eight check succeeded. On a full rerun, 15 designs returned different representatives of equivalent assignments. None changed the questions admitting a solution, any per-design outcome or any aggregate table. The earlier implementation kept the first witness found, which depended on graph traversal order.

Revision `4ed186f8` retains a canonical witness in `height_common_maps_v2`. For each query it selects the lexicographically least feasible core panel map in sorted source-panel order. The ordering of parallel stitches and leaves is fixed. A regression test reverses the order of the graph isomorphisms and checks all witnesses. The original archive remains available on the server.

The new pilot receipt is `f81c546bd62b7069` and the full receipt is `bc3170d241661a46`. Comparing the two stored archives, 13 of the 500 designs have a different representative in at least one column. Replaying both versions of every changed assignment validated all 44 witnesses. All per-image decisions and the three aggregate tables match exactly. The 13 differences compare the two stored versions, while the 15 above describe a separate replay of the original search.

## Geometric comparison

After all 500 geometric grades are sealed, use the following command to check that every actual complete outcome has an admissible witness. Report the five additional opportunities separately. The original matcher, projected coordinates, commands and denominators stay fixed. The reported stages give the first failing check in the order of assignment, command recovery, solver status, self-compliance, directed reference lengths, cutting, T2 and stable rematching. The joint gain and loss columns use the actual checks, including the ones omitted in the relaxation.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.check_height_witnesses "$star" "$(sha256sum "$star/grade_height_programs/all/done.json"|cut -d' ' -f1)"
```
