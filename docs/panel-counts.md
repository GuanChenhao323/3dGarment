# What can rewiring recover?

All experiments use the 500 development images, one seed and the frozen projected features of [the prefix search](prefix-beam.md). A graph absent from training can still be expressible in the drafting library. We report separately the 62 designs whose oriented sewing order is absent from training even after removing all free edges. The formal test split remains sealed.

## An upper bound for a fixed choice of sewn edges

Each panel has a cyclic binary word of edge positions, with one at each sewn endpoint. We retain isolated panels, count a self-stitch twice, rotate each word to its lexicographic minimum without reversing it and sort the words across panels. If these multisets disagree, no rewiring of the occupied positions can recover the exact topology. If we ignore free edges, we can apply the same test with the multiset of panel degrees. These bounds grant arbitrary new partners and flips, including assignments unavailable to an online decoder. They apply after fixing the occupied edges. Changing an early pointer can also change later generated edges in an autoregressive model.

| Inputs and decision | Both counts | Degrees | Oriented order | Binary words | Exact graph |
|---|---:|---:|---:|---:|---:|
| All 500, greedy | 279 | 272 | 263 | 171 | 166 |
| All 500, mean | 288 | 281 | 271 | 183 | 178 |
| All 500, any of eight | 382 | 361 | 348 | 285 | 270 |
| Unseen graph, any of eight (111) | 45 | 32 | 27 | 10 | 5 |
| Unseen order, any of eight (62) | 12 | 6 | 3 | 5 | 2 |

Each candidate ceiling can use a different path. Only three additional new-order designs could recover the oriented order through rewiring at fixed occupancy. With mean selection the entire set of 500 leaves room for at most five more exact graphs under that operation. See [the capacity tests](../reports/prefix_capacity_500.csv).

The [first serial disagreement](../reports/prefix_divergence_500.csv) strips free edges, retaining source panel order and boundary origins. Among 61 mean-selected misses on new orders, 41 first differed in opening attributes, 14 in opening versus closing and five on a boundary. One path failed. None first disagreed on which live edge to close. Opening attributes include the order of the two endpoints in the source record, a nuisance bit for unoriented endpoint naming. The discrepancy counts depend on serialization. Final success uses the invariant graph comparison.

## Planning before pairing

We train a separate LSTM on sequences of nonnegative integers. Each panel contributes its number of openings, closures and free edges in that order. A stop token between panels ends the plan. The inputs at each step are the projected image, previous symbol, field, panel index and number of live seams at the start of the panel. Training uses the original 10,000 geometry streams, batch orders and 18 epochs, with 338,320 targets per epoch. A smoke test uses 128 training designs for two epochs. The planner adds training cost to the frozen greedy model. This is a diagnostic comparison, without a matched extra network on the baseline.

Each field ranges from zero to 48. A panel must have at least three edges. The live count after the panel must stay between zero and 128. A seam may open and close on one panel. Stopping requires a completed seam and no live edges. We reject plans exceeding the existing 320-action budget. The original frozen edge model decides the order of opens, closes and free edges, chooses pointers and predicts opening attributes. We intersect its grammar with the remaining quantities on the current panel. There is no fallback. For each successful archived greedy stream, the original counts must reproduce the stream without a single forced change.

The shifted control gives only the planner the preceding image, wrapping at 500. The edge model always receives the original image. All shifted plans must exactly equal the corresponding predictions on their source images. We read reference geometry only after sealing both blind arms. The privileged intervention uses true counts in source panel order, including free-edge counts. It supplies neither stitch pairs nor flips. When all counts agree, predicted and privileged streams must match exactly.

[SewFusion](https://arxiv.org/html/2609.23548v1) generates discrete topology autoregressively and conditions panel geometry on that topology. Our intervention concerns the earlier choice of how many edges to allocate to each panel before assigning any partner. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) studies the complementary problem of recovering correspondences given 2D panels. Our capacity test quantifies one limit of post-generation reassignment when the choice of sewn edges remains fixed.

## Panel count results

| Group | Both counts | Degrees | Ordered opens and closes | All ordered counts | Incidence | Oriented order | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 279 | 272 | 270 | 169 | 272 | 263 | 166 |
| Predicted | 296 | 288 | 286 | 178 | 256 | 237 | 156 |
| Shifted | 4 | 1 | 0 | 0 | 0 | 0 | 0 |
| Reference counts | 500 | 500 | 500 | 500 | 288 | 238 | 224 |

All rows use 500 inputs. Two greedy streams failed. Both blind planners terminated on every image. Ordered counts retain panel order. Incidence tests the panel multigraph, including multiplicities and loops. See [counts by training support](../reports/panel_counts_500.csv) and [paired differences](../reports/panel_counts_paired_500.csv).

Predicted counts recovered both totals on 43 additional designs and lost 26 (difference +3.4 percentage points, 95% paired design bootstrap interval 0.2 to 6.6). Oriented order gained 13 and lost 39 (−5.2 points, −8.0 to −2.4). Exact graphs gained 21 and lost 31 (−2.0 points, −4.8 to 0.8). Providing true counts gained 60 exact graphs and lost two, yet oriented order gained 26 and lost 51. These outcomes can coexist because a design may already have the correct sewing order with incorrect free-edge subdivision.

On 111 unseen graphs, predicted counts raised the number with correct panel degrees from 14 to 19 and reduced oriented matches from ten to eight. On 62 new orders the predicted and reference count arms respectively matched one and three panel multigraphs. Neither recovered a single oriented order. We stopped before geometric projection. The image supplies substantial count information, but forcing a quota at decoding does not teach the frozen decoder how to realize the plan.

## Which decisions remain after specifying the panel boundaries?

This [privileged diagnostic](../reports/panel_order_probe_500.csv) fixes each position to a free edge, an opening, a closure or a panel boundary. Each opening carries two bits. One names which endpoint came first in the source stitch record and one specifies the flip. The closure points back to a live opening. In every row after the first, we supply the class at every position, then optionally disclose extra bits or pointers. Undisclosed attributes are generated autoregressively from that arm's own previous choices. All rows except the final replay still require predicted decisions.

| Supplied information | All 500 oriented | All 500 exact | Unseen graph oriented (111) | New order oriented (62) |
|---|---:|---:|---:|---:|
| Counts only | 238 | 224 | 6 | 0 |
| Position classes | 371 | 371 | 36 | 9 |
| Classes and endpoint order bit | 381 | 381 | 40 | 9 |
| Classes and flip | 415 | 415 | 53 | 16 |
| Classes and both opening bits | 415 | 415 | 53 | 16 |
| Classes and closure pointer | 402 | 402 | 55 | 22 |
| Full reference replay | 500 | 500 | 111 | 62 |

Every full replay agreed with the original action sequence. On the 62 new orders, nine succeeded with position classes alone. Of the remaining 53, seven succeeded only when given both opening bits, 13 only when given the closure pointers and 33 under neither single intervention. In this comparison “only” distinguishes the two interventions, without considering the flip-only arm. These are changes in whole autoregressive trajectories. They do not determine how many isolated errors of each type a model made. Each forced choice can alter later logits.

The upper bound on rewiring and the privileged improvements address different conditions. The former keeps the generator's own occupied positions. The latter starts with correct positions and leaves only assignment and orientation unresolved. We will test whether a model given the entire proposed class sequence can use context on both sides of each pair to predict the partner and flip together. Its first control must see the same sequence. Success on true positions alone would still require a blind comparison on model-generated positions.
## Reproduction

Use the projected feature paths, `args`, `py`, `Q`, `PAIR` and `REF` in [the transfer run](reachable-vertex.md), and `P` from [the completed prefix experiment](prefix-beam.md#reproduction). Use a fresh private directory. The shell below separates blind outputs from reference-dependent probes.

```bash
set -e
D="$Q/panel_counts"
b=("${args[@]:0:4}" "$Q/full/counts" "$Q/full/decode/blind")
for flag in --first ""; do
  "${py[@]}" scripts/audit_prefix_addresses.py "$PAIR" "$REF" "$P/draw" "$P/topology" "$D/audit" $flag
done
"${py[@]}" scripts/train_panel_counts.py "${b[@]:0:4}" "$D/small" --small
"${py[@]}" scripts/decode_panel_counts.py "${b[@]}" "$D/small" "$D/pilot" --first
"${py[@]}" scripts/train_panel_counts.py "${b[@]:0:4}" "$D/full"
for flag in --first ""; do
  "${py[@]}" scripts/decode_panel_counts.py "${b[@]}" "$D/full" "$D/out" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/score_panel_counts.py "${b[@]}" "$PAIR" "$REF" "$D/audit" "$D/out" "$D/grade" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/probe_panel_order.py "${b[@]}" "$PAIR" "$REF" "$D/grade" "$D/order" $flag
done
```

The private files `case_001.json` to `case_500.json` index the frozen validation order. The output directories keep references, action streams and scores separate. Only the aggregate CSV tables are distributed.

To reproduce the paired intersection on the server, use the completed order probe.

```bash
PYTHONPATH="scripts:${PYTHONPATH:-}" "${py[@]}" - "$D/order" <<'PY'
from pathlib import Path
import sys
from collections import Counter
from draw_port_stream import checked
from grade_stitch_vertex import sealed
root=Path(sys.argv[1])
files=sealed(root,"all")
counts=Counter()
for i in range(1,501):
    r=checked(root,files,i)
    flags=tuple(r[k]["oriented"] for k in ("order","opening","pointer"))
    counts["all",flags]+=1
    if r["novel"]:
        counts["new_order",flags]+=1
print(sorted(counts.items()))
PY
```

## Follow-up

The [matched assignment study](joint-assignment.md) tests separate versus pair-dependent orientation scores on both supplied and generated position classes. It includes a comparison of full action generation with deferring assignment and a downstream verification of the original greedy source.
