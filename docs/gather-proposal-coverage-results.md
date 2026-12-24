# S216. Four plans expose more compatible orders but few directed gathers

[Plan](gather-proposal-coverage.md) · [Counts](../reports/gather_proposal_counts.csv) · [Decision](../reports/gather_proposal_gate.csv) · [Code](../experiments/structure/gather_proposal_coverage.py)

The first Joint proposal lacked a compatible signed order on 153 of the 296 separated designs. Did the other three proposals supply the missing order with a usable set of gather commands? We retained the [existing table lookup](degree-coverage-results.md) for all candidates, including the first. We allowed the reference to choose a candidate and a consistent signed assignment for each test. This measures list coverage. Neither a selector nor geometry participates.

| Separated images, n = 296 | Order | Correct gather count | Exact sites | All donors | All gather amounts | All instructions |
|---|---:|---:|---:|---:|---:|---:|
| First |143|57|57|52|4|3|
| Original four |178|67|67|62|4|3|
| Presence four |180|67|67|62|4|3|
| Degree four |181|67|67|62|4|3|

Each stage requires a single candidate meeting all preceding conditions. The final column also checks the remaining instructions, including ease. A correct count and order were necessary for exact sites. In these lists the two coverage totals happened to coincide. This does not imply that every count-correct proposal placed the gathers correctly. The two tests can select different witnesses.

## Where the additional hits came from

Among the 153 first-order misses, Original supplied 35 new signed orders. Nine also recovered all gather sites and donors. None gained all gather amounts. One more directed hit came from a design where the initial order was already correct. The two diversity controls supplied 37 and 38 new orders and each recovered nine new sets of directed gathers on the same population of 153. No amount gains appeared in either list.

On all 500 images Original raised signed order coverage from 301 to 350 and directed coverage from 175 to 193. Of the 49 newly compatible designs, 17 had at least one proposal with all donors correct, eight also had all gather amounts and six had all instructions. The last six came from outside the separated population. On the 111 unfamiliar contours the corresponding new counts were 10, one, zero and zero. Among the 42 novel graphs there were four new compatible orders but no directed hit.

## Decision

Nine is below ten and 9/35 is below one third. The transfer check passed. The planned follow-up on drawing additional proposals is not triggered. Of 178 separated designs with an available order, 111 had no compatible proposal with the right gather count. Check whether this count bottleneck persists for the neural reader on the actual first drawing. A target count can isolate the ranking of addresses, but an autonomous test must predict the count from the image.

## Replay

Use the [same server environment](sewn-spacing-replay.md). The program reads sealed lists and grades, rechecks all original named instruction levels and the S209 order and separation against the same reference. It masks nongather roles on both sides and repeats the component matching, retaining panel cycles and seam flips. The archived raw geometry and target data stay on the server. Append `--published` to recheck an existing result.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_gather_proposal_coverage.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_proposal_coverage "$star" "$paired" "$refs"
python -B -m pytest -q -p no:cacheprovider tests/test_gather_proposal_reports.py
```
