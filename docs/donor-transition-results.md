# S234. More donor reversals came mainly from detecting previously missed gathers

[Protocol](donor-transition.md) · [Code](../experiments/structure/donor_transition.py) · [Transitions](../reports/donor_transition_flows.csv) · [Uncertainty](../reports/donor_transition_intervals.csv) · [Crossed readers](../reports/donor_transition_scores.csv) · [Non-gather breakdown](../reports/donor_transition_false.csv) · [Decision](../reports/donor_transition_gate.csv)

## Where did the additional reversals come from?

Of 1,262 geometrically matched reference gathers, Original reversed 37 and CE reversed 54. Both used the same original geometric transfer. The table keeps a missed gather distinct from an incorrect donor.

| Original decision | CE missed | CE correct | CE reversed | Total |
|---|---:|---:|---:|---:|
| Missed |133|120|12|265|
| Correct |48|904|8|960|
| Reversed |1|2|34|37|
| Total |182|1,026|54|1,262|

Twelve previously missed gathers became reversed and one reversal became a miss. Eight correct directions became reversed and two reversals became correct. Thus 11 of the net 17 extra reversals came from expansion of the selected sites. Of the 12 new reversals on previously missed gathers, ten were on designs lacking a compatible signed order. On the separate signed transfer the net inflow from misses was zero (three each way) and that from correct directions was four (five against one).

## Donor choice on identical requests

Ignore the gate for this diagnostic. Compare the two directional scores even when the highest score was for a non-gather. No donor scores tied. Each interval resamples 308 distinct generated plans, weighting the selected clusters by the number of eligible stitches in each bootstrap draw.

| Reference map | Eligible gathers | Original correct | CE correct | Gained / lost | Change, percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Geometric |1,262|1,198|1,197|9 / 10|−0.08 (−1.25, +1.03)|
| Signed before construction |1,028|967|970|9 / 6|+0.29 (−0.74, +1.48)|

Neither interval excludes zero. These comparisons do not establish equivalent accuracy. On the 301 order-compatible designs, CE gained seven geometric donor choices and lost four. On the other 199 it gained two and lost six.

## Autonomously selected sites and donors

Every reader below sees the same predicted layout. The first letter selects gather sites and the second selects donor directions (o for Original, c for CE). A gather takes the frozen conditional median for the selected donor. All 500 images remain in each column. The 3,834 unmatched addresses and 199 incompatible orders prevent full credit under the corresponding assignment.

| Reader | All geometric roles | All signed roles | All signed amounts |
|---|---:|---:|---:|
| oo |165|212|144|
| oc |165|212|144|
| co |173|232|147|
| cc |173|231|147|

Using Original's direction on CE's sites gained one complete signed set with no increase in complete geometric sets or correct numerical programs. Do not replace the direction head. Neither crossed result is an independent redrawing.

## Which non-gathers benefited?

On 8,133 matched plain seams CE repaired 35 false gathers and introduced 34, taking errors from 86 to 85. On 763 ease seams it repaired 37 and introduced 18, reducing errors from 127 to 108. Thus 19 of the 20 net recoveries came from ease. The 108 remaining errors affect 14.2% of matched ease seams compared with 1.0% of plain seams. The labels come from the [program convention](ease-semantics-results.md). The two classes impose different admissible lengths even though they share a non-gather role here.

## Replay

Use the [same server environment](sewn-spacing-replay.md) and [S233 archives](role-transfer-results.md#replay). The procedure reconstructs both readers' original commands, checks all S224 and S233 role endpoints per design and verifies the transition marginals.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_donor_transition.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.donor_transition "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_donor_transition_reports.py
```

Add `--published` to the module command for reproduction against the saved results. First eight `8ab87187`, all 500 `6eaac8db`.
