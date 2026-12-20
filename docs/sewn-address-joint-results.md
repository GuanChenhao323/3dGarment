# Only three structural gains become joint successes on Joint Free

[Protocol](sewn-address-joint.md) · [All outcomes](../reports/slotjoint_counts.csv) · [Paired changes](../reports/slotjoint_pairs.csv) · [Transitions](../reports/slotjoint_trace.csv) · [Decision](../reports/slotjoint_gate.csv)

All 500 first proposals yielded a drawing. Three lacked any match, 181 had a complete initial correspondence, and there were no solver failures. The same 10 mm budget applied to both readers. Named and Ordinal read the same raw drawing, with no change to the graph or panel origin. The pilot reproduced all 16 Equality grades.

| Reader | Full by initial map | T2 | Verified | Joint | Cutting failures | Repaired / damaged seams | IoU | F1 | Chamfer mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw, equality requests | 41 | 0 | 0 | 0 | 77 | 0 / 0 | .7454 | .7691 | 20.201 |
| Equality | 41 | 101 | 66 | 35 | 76 | 4,627 / 103 | .7407 | .7688 | 17.615 |
| Separate | 60 | 123 | 87 | 52 | 73 | 4,837 / 75 | .7428 | .7688 | 16.864 |
| Named | 87 | 105 | 78 | 71 | 70 | 4,612 / 124 | .7423 | .7635 | 16.888 |
| Ordinal | 93 | 105 | 77 | 74 | 69 | 4,644 / 114 | .7422 | .7640 | 16.882 |
| Declared, privileged | 181 | 142 | 100 | 100 | 77 | 5,094 / 0 | .7433 | .7687 | 16.780 |

The [structural test](sewn-address-development-results.md) allowed any consistent signed mapping. The geometric test fixes the mapping from the initial drawing. These are distinct tests. Four designs missed by both structural readers still had full commands by the initial geometric map for both readers.

Of 11 structural gains, seven had a complete initial correspondence. All seven gained full command recovery on that map. Only three satisfied their own requests and passed verification. Those same three already passed verification under Named. The one structural loss lost its full command under geometric correspondence but failed verification with both readers. Among the other 488, one previously verified design failed. Joint success gained three and lost none (+0.60 percentage points, 95% grouped interval 0 to +1.65), while verification gained none and lost one. The predeclared verification requirement failed.

Six of the 111 unfamiliar contours and none of the 42 new graphs had complete initial matches. Neither reader verified a single design in those subsets. Changing how the command refers to a seam cannot supply missing partners. The privileged result illustrates remaining limitations even with declarations available at projection.

## Replay

Run `experiments/structure/joint_sewn.py ROOT PAIRED execute`, then replace `execute` with `grade --refs REFERENCES`. Run each with `--first` before the full command, or use `--published` on a finished archive. Inputs are the [neutral projections](neutral-joint.md) and [sealed Joint readers](sewn-address-development-results.md). Revision f5f8aa26. Execution 4e82acd3, grade 2138fa2f.
