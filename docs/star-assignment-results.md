# Most missing graphs lack even the required distribution of degrees

[Protocol](star-assignment.md) · [Counts](../reports/starhall_counts.csv) · [Decision](../reports/starhall_gate.csv)

The three sources are Joint's first proposal and both independent 8B generators on the same image. The expanded pool includes the other three Joint proposals. All entries count images for which the target passes an existence test. The first three allow arbitrary panel relabeling and ignore conflicts between neighboring panels. Contacts includes self stitches and the unordered multiplicities of distinct neighbors. The last three require global graph agreement. Loose permits differences in the relative ordering and orientation of parallel seams. Strict requires the two panels to agree on both. Intact permits no recombination.

| Support | Pool | Presence | Degree | Contacts | Loose | Strict | Intact |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Three | 484 | 360 | 350 | 341 | 341 | 329 |
| 500 | Expanded | 490 | 419 | 411 | 402 | 402 | 381 |
| 111 unfamiliar | Three | 106 | 53 | 47 | 42 | 42 | 38 |
| 111 unfamiliar | Expanded | 108 | 69 | 65 | 60 | 60 | 55 |
| 42 novel | Three | 38 | 11 | 7 | 6 | 6 | 6 |
| 42 novel | Expanded | 40 | 20 | 17 | 16 | 16 | 14 |

Removing the cap added one graph on 500 and none on the 42. The expanded pool covered ten more novel graphs. Eight were already among its intact proposals. The remaining two fall short of the four needed to take recombination to signed orders. Relaxing only order and flip compatibility added zero graph hits.

For the expanded pool, even if we were free to reconnect all panels, 22 of the 42 novel designs still lack the required multiset of degrees. At least one local choice must change on seven of these, two on six and three or more on nine. For each nonzero minimum we store a subset of slots with too few compatible target items and a matching attaining the deficit. These are statements about the choices the models emitted. They place no upper bound on a generator that can change a panel's occupied edges. We therefore [change the proposal objective](degree-coverage.md).

## Replay

Revision 8736f687, first eight ba20d4c3, full 71c29175. After the [proposal run](merge-stars-results.md), use `python -B experiments/structure/star_assignment.py "$star" "$paired" "$refs"` with `--first`, without it, then with `--published`.
