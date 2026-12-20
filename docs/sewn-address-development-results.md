# More complete commands from the same Joint lists

[Protocol](sewn-address-development.md) · [Counts](../reports/slotdev_counts.csv) · [Changes](../reports/slotdev_pairs.csv) · [Decision](../reports/slotdev_gate.csv)

The fixed reader transferred to Joint. Both readers used all 301,662 training stitches. We reproduced the stored Named operations and four cumulative checks on every one of the 2,000 proposals. These are 500 development designs with four proposals each. Neither reader changes the topology or the ranking.

| Selection | Signed order | Type, Named → Ordinal | Directed role | Full |
|---|---:|---:|---:|---:|
| First | 301 | 166 → 174 | 158 → 168 | 100 → 110 |
| Frozen Procedure | 306 | 170 → 178 | 162 → 172 | 102 → 112 |
| Reference best of four | 350 | 183 → 191 | 174 → 184 | 106 → 116 |

On the first choice, 11 full gains and one loss give +2.00 percentage points (95% bootstrap +0.63 to +3.57 across 325 groups). Directed roles gained 12 and lost two. The fixed first choice with Ordinal exceeds the full count accessible to Named with reference selection. Repeated use of this development set limits the interpretation of these intervals.

Nine of ten net full gains occurred outside the 111 unfamiliar contours. Inside that subset the full count rose from two to three, even with reference selection. On the 42 unseen multigraphs four first choices and eight lists contained a signed-order match. None had a correct type assignment on the whole design. The [gate](sewn-address-development.md) permits a Joint drawing test. It provides little evidence for style generalization. The [8B test](sewn-address-drawings.md) separately measures transfer across generators.

Run `experiments/structure/develop_sewn.py FEATURES DATA SERIAL PLAIN ROOT PAIRED predict`, then replace `predict` with `grade --refs REFERENCES` using the [original inputs](heldout-choice-replay.md). For each stage run `--first` and then the full command. On sealed outputs pass `--published` to replay the entire study. Revision 5f5ca32e, prediction 657a88f4, grade dd07cad0.
