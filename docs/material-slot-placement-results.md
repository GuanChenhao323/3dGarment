# Placement is necessary on five additional images but the network misses them

[Protocol](material-slot-placement.md) · [Outcomes](../reports/slotplace_counts.csv) · [Paired differences](../reports/slotplace_pairs.csv) · [Choice sets](../reports/slotplace_combos.csv) · [Decision](../reports/slotplace_gate.csv)

We kept the Adaptive operation type and donor on each stitch. We asked whether a proposed number had to be applied to a new stitch or whether another existing command with the same role would suffice. This experiment uses the same 500 first proposals as the [acceptance test](material-slot-acceptance-results.md).

## Changing one permission at a time

The reference chooses values under one consistent signed correspondence for each design and condition. We reproduced both earlier endpoint counts on every image.

| Available original numbers | Original locations of predicted values | Any compatible location |
|---|---:|---:|
| Single default | 119 | 125 |
| Both compatible originals | 121 | 126 |

Seven designs were correct only under the broadest condition compared with the narrowest. Of those, five required a new placement even if both original offers were available. One required the other original number even if the slots could move. One could be restored by either change alone. None required both. The five that required movement all came from the eleven designs that first became numerically possible with the new values. This is a reference-assisted result and does not establish a useful assignment rule.

## Predicting the new locations

Each training example was a directed stitch and one proposed value of its type. The 2,000 shadow predictions supplied 25,312 such comparisons. Substituting that value for the original corrected 1,130 individual instructions and damaged 2,143. We trained matched networks to estimate the change in the hit indicator. Both saw the old number, the proposal, current use, multiplicity and other readers' agreement. Context additionally saw whether other users shared endpoints at panel level, boundary distances, degrees and agreement with the old number. Restricted used the contextual scores but allowed only the initially assigned value.

| Method | Complete instructions / 500 | Recovered among 11 newly possible | Stitches using a number outside the original two choices |
|---|---:|---:|---:|
| Adaptive | 115 | 5 | 0 |
| Group acceptance | 116 | 5 | 0 |
| Local | 114 | 4 | 836 |
| Context | 112 | 2 | 540 |
| Restricted | 113 | 2 | 0 |

The two choices in the last column are the original default and the amount initially assigned to that stitch. Context changed the placement on 169 designs. It recovered none of the seven opportunities. It lost one additional full program and gained none against Restricted. Against Local it gained none and lost two (−0.4 percentage points, 95% grouped interval −1.05 to 0). Context did not meet the projection criterion. All options, including the broadest reference assignment at these roles, remained at three full programs out of 111 unfamiliar contours and zero of 42 novel panel graphs. Optimizing numerical assignment alone on this fixed support cannot improve those two results. Do not use this comparison as evidence against context in other representations.

## Reproduction

Run from revision 4f81a613 after the [activation study](material-slot-acceptance-results.md) with one CPU thread. Run `python -B experiments/structure/place_material_slots.py "$star" "$paired" execute`, then replace `execute` with `grade --refs "$refs"`. For each stage run with `--first`, then without it, then with `--published`. Pilot training used 1,504 comparisons. Prediction receipts begin e12d1e51 and 3b222730. Grading receipts begin ec13a95f and 42e1956c.
