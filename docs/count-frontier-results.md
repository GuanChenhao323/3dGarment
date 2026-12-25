# S174 and S178. Distinct stitch counts improve four-candidate coverage

[Search protocol](count-frontier.md) · [Displacement protocol](count-displacement.md) · [Replay after the solver limit](count-frontier-replay.md) · [Scores](../reports/count_frontier_scores.csv) · [Pairs](../reports/count_frontier_pairs.csv) · [Search diagnostics](../reports/count_frontier_gate.csv) · [Transitions](../reports/displacement_flows.csv) · [Losses](../reports/displacement_counts.csv)

## Coverage with reference selection

Start with the same Joint action stream and return up to four proposals. Original selects distinct graphs, Degree rewards new degrees at panel slots, and Distinct returns the best available plan at different stitch counts. The evaluator can accept any proposal meeting the requirement in a column. A correct signed order preserves cyclic sewn-edge order and orientation. Exact adds the free-edge structure. Program requires complete named instructions under a signed correspondence. Each reports its own best case for a design. Neither the list nor a signed match establishes correct generated coordinates.

| Population | List | Stitch count | Both counts | Graph | Signed order | Exact | Program |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 images | Original |397|393|375|350|209|106|
| | Presence |400|395|378|352|212|106|
| | Degree |398|394|378|353|210|106|
| | Distinct |428|424|395|366|218|108|
| 111 unfamiliar contours | Original |66|63|54|39|10|2|
| | Degree |66|63|55|40|11|2|
| | Distinct |76|73|57|41|9|2|
| 42 novel graphs | Original |22|19|14|8|5|0|
| | Degree |22|19|14|8|5|0|
| | Distinct |26|23|14|8|4|0|
| 159 prior count misses | Original |65|63|54|44|30|6|
| | Degree |66|64|57|47|30|6|
| | Distinct |93|91|73|60|38|8|

The search recorded 2,514 interval calls. Two designs stopped at a solution limit and kept their certified prefixes. No case hit the node limit or exhausted the count domain. The 1,998 returned proposals expose 1,998 distinct counts summed over images. The 2,000 Original proposals exposed 1,131. Output budgets were equal, compute was not matched.

## Which proposals changed the outcome?

Distinct gained 20 signed matches over Original and lost four. The paired change was +3.2 percentage points (95% design bootstrap interval +1.4 to +5.2). Against Degree the counts were 19 and six (+2.6 points, +0.6 to +4.6). Each new signed hit against those controls introduced a stitch count missing from the respective list. On the 159 selected misses, 12 signed hits lay outside the [previous union](interface-split-results.md) of Original and nine trained variants. This is an increase in proposal coverage even if the evaluator could always select the right member of that union.

On unfamiliar contours the gain over Original was four against two losses (+1.8 points, −2.7 to +6.3). On novel graphs one gain and one loss cancelled. Exact coverage fell by one against Original in each subgroup. These results do not establish that the method generalizes to new topologies.

## Why a count alone cannot resolve the losses

Of the 31 designs newly reaching the target count against Original, 20 reached a signed order, four reached the cyclic order with incorrect orientation, and seven matched both counts but missed the degree multiset. In all four lost signed matches the chosen candidate at the correct count cost strictly less than the signed Original witness under the frozen image score. Three stopped at both counts and one at cyclic order. Any change that adds the same cost to both candidates at that count preserves this ranking. Against Degree five of six losses also had a strict gap and one lacked the count within four slots.

The registered selector criteria pass. Test blind selection with the same auxiliary signals on the controls and Distinct. For later changes to proposal generation, preserve alternatives within a count. Reweighting the count alone cannot reverse the four observed strict rankings.

Prediction `770ea0d9`, grade `eb7d06fc`, displacement `bf354ff3`. Public checks reproduce all prior control totals and reconcile signed wins and losses with the transition table.
