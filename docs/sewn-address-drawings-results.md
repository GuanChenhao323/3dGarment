# A few additional complete 8B programs come with more damaged seams

[Protocol](sewn-address-drawings.md) · [All outcomes](../reports/slotdraw_counts.csv) · [Paired differences](../reports/slotdraw_pairs.csv) · [Decision](../reports/slotdraw_gate.csv)

Both models generated their own panel coordinates and connections from the same 500 development images. The lookup read only names, boundary slots, connections and flips. Each row includes failures. Joint requires independent verification, a fully recovered command set and satisfaction of those commands after projection. The T2 column is the existing development seam check, which allows incomplete correspondence.

| Generator and reader | Full rules | T2 | Verified | Joint | Cutting failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry Equal | 34 | 102 | 65 | 34 | 49 | .6785 | .6264 |
| Geometry Named | 70 | 109 | 76 | 63 | 28 | .6802 | .6267 |
| Geometry Ordinal | 73 | 103 | 76 | 66 | 36 | .6798 | .6242 |
| Program Equal | 32 | 96 | 59 | 32 | 50 | .6703 | .6129 |
| Program emitted | 67 | 108 | 76 | 64 | 38 | .6712 | .6105 |
| Program Named | 64 | 104 | 73 | 58 | 30 | .6719 | .6097 |
| Program Ordinal | 68 | 104 | 73 | 62 | 42 | .6716 | .6103 |

Geometry had 26 rejections, ten additional designs without any match and 141 complete matches. Program had 32, 11 and 126 respectively. There were no solver failures. On the 111 unfamiliar contours neither Geometry reader had a complete match.

On Geometry, Ordinal gained four joint successes and lost one (+0.60 percentage points, 95% grouped interval −0.34 to +1.79). Verification gained one and lost one. Cutting failures increased on ten and decreased on two. Stitch F1 fell by .002445. Of 7,823 matched stitches, correct commands fell from 6,673 to 6,529. Relative to the common raw drawing, repaired stitches went from 259 to 284 and newly invalid stitches from 68 to 205. In the secondary arm four net joint gains coincided with twelve additional cutting failures. Each arm uses the original evaluator on a fixed initial correspondence, followed by a geometric rematch.

Keep Named on Geometry. The extra whole-design command hits came with fewer correct individual commands, fewer T2 passes, unchanged verification and more damage. [Inspect where the losses occur](sewn-address-failures.md) before considering changes.

## Replay

Revision c98d02aa. With the original [8B archives](rooted-reader-results.md) and the [Joint study](sewn-address-development-results.md), run `experiments/structure/draw_sewn.py VAL ADDRESS_ROOT ROOT PAIRED execute` and then replace `execute` with `grade --refs REFERENCES`. Run each stage with `--first` before the full pass. Replay completed stages with `--published`. Execution 77691e02, grading e84c0212. Do not publish model drawings or individual records.
