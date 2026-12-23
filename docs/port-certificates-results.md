# S63. Ranking distinct sewing graphs

The [four-proposal test](port-menus.md) measures the gap between choosing a named panel graph and having a suitable one in a short list. It solves several integer programs per query. Here we check the scores with an independent search and keep its output separate from that experiment. [Protocol](port-certificates.md) · [Search](../experiments/structure/rank_port_graphs.py) · [Audit](../experiments/structure/certify_port_graphs.py)

## What is distinct?

An occupied slot records the multiset of names it joins. A self stitch contributes two entries. An unused slot has a separate absent state. Consequently an isolated panel differs from no panel. Two layouts with different curve types or free edge locations can still have the same named graph. Two named graphs may coincide after arbitrary panel renaming. Only the independent structural evaluator performs that final comparison.

## Why is the score an upper bound?

Use the local options and nine-decimal scores of [S57](port-panel-results.md). Each option at slot $p$ determines a message $c_{pq}$ for each other slot $q$. This is the sorted list of common contact ordinals and flips, augmented in Typed by the directed operation. The list can be empty. Feasibility requires the two copies of each list to agree. Self stitches are internal to a single option and require no message.

A search node restricts each slot to a domain $D_p$. Even if the locally best panels cannot be sewn to one another, the sum of their scores bounds every feasible selection in these domains.

$$
U(D) = \sum_p \max_{i\in D_p} s_p(i).
$$

For a given message value, let $A$ and $B$ be the best endpoint scores among options using that value. Add $\lfloor(B-A)/2\rfloor$ to all such options on the first side and subtract the same quantity on the other side. Scores are in integer billionths. Any consistent assignment gains and loses the same amount. Maximizing slots independently still gives an upper bound. Four sweeps are a computational choice. The bound is valid even with zero sweeps. The use of compensating local scores is related to [dual decomposition for inference](https://people.csail.mit.edu/tommi/papers/SonGloJaa_optbook.pdf).

## What certifies the ordering?

Pop the largest bound. If two local maximizers disagree on a message, require the first value on both ends in one child and exclude it from both in the other. This partitions all feasible assignments. Only one local maximum has to be recomputed in each child. If all agree, the bound is attained. An assignment without stitches cannot enter the output.

After attaining a bound, partition the remaining graphs by the first slot at which the neighbor multiset or occupancy changes. This adapts [Lawler's enumeration procedure](https://doi.org/10.1287/mnsc.18.7.401) to the equivalence classes above. All variants sharing that node's winning graph are dominated there. A graph can also occur in another node. Keep its first appearance, since the queue gives a nonincreasing sequence of attained bounds. Continue splitting even when the current graph was already emitted. Stop after four distinct graphs, exhaustion, or 20,000 popped nodes. The last condition leaves a partial result if the queue still has entries.

This certifies the integer objective under the finite named vocabulary. It imposes no guarantee about the target design. Two tied solutions need not use the same local panels. We therefore check the archived eight-decimal values, agreement to $10^{-5}$, ordered named graphs and complete plans separately. A plan includes the curve classes, endpoints, flips and predicted instructions before continuous coordinate generation.

## Checks

The [enumeration test](../tests/test_rank_port_graphs.py) compares the search with all assignments on a three-slot cycle. It covers absences, self joins, alternative role labels, coincident scores, negative scores and a node cap. A [second test](../tests/test_certify_port_graphs.py) checks that equal scores or graphs cannot conceal differing plans or incomplete lists.

## Pilot

The [pilot comparison](../reports/port_certificates_first.csv) checks four proposals in each arm on ranks 1–8 and 113–120. All 128 archived scores matched to eight decimal places. For Plain, ten of 16 ordered lists also matched at every named graph and complete plan. For Typed, 13 of 16 matched. The maximum nodes popped for a single search were 277 and 846, respectively.

Examining each position, 17 plans differed. All 17 paired graphs agreed up to renaming. Two positions disagreed on the oriented boundary. On one Plain input the fourth named graph in the original list had no copy in the independent four. Equal objective values therefore do not justify replacing even a whole list with another solver's output. The [follow-up](port-graph-classes.md) counts distinct graphs after renaming while retaining both original lists.

## Ranking on the full development inputs

The [integer search](../reports/port_graph_ties_all.csv) returned four distinct named graphs for every input in both arms. Every first plan, including instructions, matched the sealed S57 prediction. In Plain, 198 lists contained an exact integer tie. In Typed, 185 did. None included a tie at first place among named graphs. This does not rule out tied local options representing the same graph. The [full comparison](../reports/port_certificates_all.csv) reproduced all 4,000 objective values to eight decimals. Entire ordered lists of named plans agreed for 330 of 500 Plain inputs and 383 of 500 Typed inputs. The S62 evaluation retains its original lists.

For each input we counted unique predicted panel multigraphs and then unique oriented boundary layouts under panel renaming. The second test preserves free positions, flips and cyclic stitch order. We sum counts across inputs, so the same layout on two different inputs counts twice. We use no reference data for these numbers.

| Planner | Named proposals | Distinct graphs | Additional boundary variants on those graphs | Repeated boundaries |
|---|---:|---:|---:|---:|
| Plain | 2,000 | 1,673 | 160 | 167 |
| Typed | 2,000 | 1,676 | 167 | 157 |

Filling the list only with different graphs removes 167 distinct Typed boundary alternatives. Removing repeated boundaries alone would free 157 positions. These operations can have different effects on missing contacts and misplaced free edges. Neither count measures correctness.

## Reproduction

Use the [server setup](port-panel-results.md#replay) with the existing S57 and S62 archives. The run does not require the reference path. Restrict the shell to one of the allowed CPU cores. On a fresh run, produce the S62 pilot with `port_menus.py` and `--first` before the following commands. To verify a completed archive in place, add `--published` to the appropriate stage after the corresponding report is committed.

```bash
s=experiments/structure
call=("${cpu[@]}" "$s/certify_port_graphs.py" "$ft" "$star" "$paired" "$v/features" "$v/../features")
"${call[@]}" --first
"${call[@]}"
# Wait for both independently generated lists to finish before comparing them.
"${call[@]}" --check
```

The first command fits the 128-design check, fits 10,000 training rows and compares the two pilot lists. The second audits the pilot before generating all inputs and verifies that pilot predictions replay exactly. The third reads both complete archives and verifies all prediction hashes, the pilot subset, the input identities, the engine and protocol before comparing. The two prediction folders are separate. No choices are replaced using these comparisons.

## S64. Holding four different multigraphs

For each input, walk down the same ranking until four different multigraphs are available, preserving the first alternative for each. The [pilot](../reports/port_classes_first.csv) and [full generation](../reports/port_classes_all.csv) both reached the requested count without a node or list limit. We fetched prefixes in batches, so the number physically returned exceeds the number needed to reach a fourth graph. The initial four proposals were already available. All counts below describe the generated lists alone.

| Planner | Inputs with a repeated graph | Mean rank of fourth distinct graph | Maximum rank | Inputs losing a distinct boundary | Boundary losses | Boundary additions |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 306 / 500 | 4.896 | 9 | 141 | 160 | 327 |
| Typed | 301 / 500 | 4.910 | 9 | 148 | 167 | 324 |

For example, two panels may be connected by exactly two stitches in both proposals, yet the proposals may differ in the number of free edges between the stitches. Counting only different multigraphs discards one such alternative. The increase in distinct structures cannot establish whether the discarded or added boundaries resemble the intended designs.

### Target coverage

On the [original S62 lists](../reports/port_menu_scores.csv), the correct multigraph was present in the first four proposals on 368 Plain and 365 Typed inputs, compared with 320 and 315 at rank one. On the 42 unfamiliar graphs, both lists contained six target graphs. Only two Plain and three Typed lists included the exact oriented boundary. Even with access to the answer during selection neither list met the thresholds of ten graphs and five contours.

Selecting the first graph absent from training when available gained one unfamiliar graph per arm. It lost 298 Plain and 281 Typed hits among the 458 familiar targets. We reject this rule.

The [controlled comparison](../reports/port_class_hits.csv) changes only which alternatives survive from the same integer ranking. Filtering repeated graphs yielded four additional graph hits for Plain and three for Typed. None came from the unfamiliar subset. Neither arm lost an exact boundary hit. With or without filtering, only one Typed list among the 42 contained the complete instruction sequence with all free positions correct. These are upper bounds for choosing from these lists. The [decision rule](../reports/port_class_gate.csv) favors changing proposal generation over reranking these four proposals.

Run `port_menus.py` with the same five inputs as the independent search for the original S62 pilot and full lists. Use `grade_port_menus.py` with the four grading inputs to reproduce the training membership policy and target coverage.

## Reproduction

Use the [server setup](port-panel-results.md#replay) with the existing S57 and S62 archives. The run does not require the reference path. Restrict the shell to one of the allowed CPU cores. On a fresh run, produce the S62 pilot with `port_menus.py` and `--first` before the following commands. To verify a completed archive in place, add `--published` to the appropriate stage after the corresponding report is committed.

```bash
s=experiments/structure
call=("${cpu[@]}" "$s/certify_port_graphs.py" "$ft" "$star" "$paired" "$v/features" "$v/../features")
"${call[@]}" --first
"${call[@]}"
# Wait for both independently generated lists to finish before comparing them.
"${call[@]}" --check
```

The first command fits the 128-design check, fits 10,000 training rows and compares the two pilot lists. The second audits the pilot before generating all inputs and verifies that pilot predictions replay exactly. The third reads both complete archives and verifies all prediction hashes, the pilot subset, the input identities, the engine and protocol before comparing. The two prediction folders are separate. No choices are replaced using these comparisons.
