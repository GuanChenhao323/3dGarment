# Boundary directions reduce cutting failures with little change in verified drawings

The [predeclared primary model](chord-frame.md) added both chord components to Free training. Frame passed the development thresholds, including a narrow margin on stitch F1. Its clearest effect was on cutting. Signed verification and signed Joint each gained four designs and lost three. The paired 95% interval for either net difference was −0.8 to 2.0 percentage points.

| Training | Complete | Signed verified | Signed Joint | Cut failures | T2 | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | 184 | 111 | 87 | 80 | 181 | .740994 | .769419 |
| Frame | 186 | 112 | 88 | 65 | 181 | .741261 | .768514 |
| Axial | 188 | 114 | 90 | 77 | 182 | .740682 | .770434 |
| Cross | 184 | 110 | 86 | 78 | 180 | .741383 | .769798 |

[All 500 and fixed subsets](../reports/chord_frame_scores.csv) · [Paired intervals](../reports/chord_frame_pairs.csv) · [Development decisions](../reports/chord_frame_gate.csv)

Frame removed cutting failures on 22 designs and introduced seven. The net difference was −3.0 points (−5.2 to −1.0). Mean F1 decreased by .000905, within the .001 point-estimate tolerance. Its interval extended to −.007220. This gate cannot establish noninferiority. Axial also passed but remains an ablation.

On the 177 exact structures, both Free and Frame achieved 76 signed verifications and 59 signed Joint passes. Frame recovered complete matching on four of the 59 initial misses, with zero signed verifications in that group. On 111 unfamiliar signed contours verification fell from three to one. No model recovered complete matching on any of 42 new panel graphs. Retain Free as the control. Further work on directional losses should test cutting alongside structure and correspondence.

The 128-design replay reproduced the original control. Both training receipts, final weights, complete generation and grade archives, parent identities and all three tables were checked on the server. Full fit receipt `715721518462e33ff4d0d8dacccbe919a294d41a241387f8283ada7c814c7b11`, drawing receipt `6f2273bc412437c2881f227edc28282b80f878146dcadaaeab0c96ed7dbdf213`, grading receipt `cbd22d1657af18caa2dd618134513b95108afaadf7df59036321f9f947174878`. Use the train, draw and grade scripts for chord_frame in experiments/structure with their original arguments. The drawing and grading scripts support `--published`.
