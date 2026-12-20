# An oracle switch adds only one complete program

[Protocol](cross-draft-choice.md) · [All costs](../reports/crosschoice_counts.csv) · [Direction transitions](../reports/crosschoice_gains.csv) · [Decision](../reports/crosschoice_gate.csv)

Keep the first Joint proposal on every image and the same two readers, Ordinal and Port Whole. For each design a reference can select either whole set of commands, or choose one complete command at each seam. A single signed cyclic correspondence must work for all choices on the garment. Each column is optimized independently. All 199 designs with no matching signed order fail every method.

| Selector on 500 | Correct types | Also donor | Also amount |
|---|---:|---:|---:|
| Ordinal | 174 | 168 | 110 |
| Port Whole | 191 | 174 | 107 |
| Better whole program per design | 208 | 194 | 117 |
| Best per seam | 212 | 201 | 118 |
| Best per seam with rotated auxiliary readings | 201 | 185 | 112 |

Among 111 unfamiliar contours the switch increases directed coverage from six to nine but recovers the same three full programs. Of 42 novel graphs only four had a compatible order. They still required at least 32 type changes over 212 seams. The training criterion failed. Selection among these instructions cannot supply the missing commands.

Of 26 images gaining a whole directed program by moving from Ordinal to compatible ports, only three gained a full program even with privileged per-seam selection. On the other 23 no correspondence can simultaneously recover all roles and values using the offered commands. At least 115 command changes would be required in total, allowing any correspondence and charging one per incorrect seam. The minimum does not restrict remaining mistakes to numerical fields. The existence of a correct direction assignment makes a pure numerical repair possible but does not tell us how many parameters it takes.

Replay with revision 5efc2815 after the [field experiment](cross-draft-fields-results.md). Run `python -B experiments/structure/cross_draft_choice.py "$star" "$paired" "$refs"` with `--first`, without it, then with `--published`. Pilot e044dadb and full 5990c568.
