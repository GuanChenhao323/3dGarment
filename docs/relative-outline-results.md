# What changes when a model learns how similar panels differ?

## Initial assignment

The [training plan](relative-outlines.md) tests a geometric intervention. All models use the original Joint plan generated from the image, Separate requests, the same two closure steps and the same controls for curves and placement. Free uses the archived vector head. Individual adds supervision on each member of a pair of similar panels. Relative supervises differences between their directional supports instead. None receives a reference panel or a reference assignment at inference.

The pilot reproduced the original two training epochs and Free parameters on 128 designs. The two new heads used 18 epochs, 301,662 stitches and 108,576 ordered panel comparisons per epoch. The old and new drawings were sealed before scoring. The full grading pass re-established every initial Free correspondence. All 500 plans yielded drawings in all three conditions.

| Head | Matched stitches | Above 3 mm | Complete designs | Cut failures | Complete and cut-safe | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 10,158 | 1,246 | 184 | 83 | 177 | .741085 | .769398 |
| Individual | 10,198 | 1,242 | 188 | 79 | 181 | .742095 | .772328 |
| Relative | 10,172 | 1,273 | 189 | 78 | 182 | .741952 | .771625 |

Relative gained six complete designs over Individual and lost five (+0.2 percentage points, paired 95% bootstrap interval −1.2 to +1.4). Against Free the counts are 11 gains and six losses (+1.0 points, −0.6 to +2.6). Relative improved IoU by .000867 over Free (interval .000159 to .001566) but was slightly lower than Individual. The difference in F1 versus Free was .002227 (−.005014 to +.009496). Relative also has 27 more initial violations than Free on different matched sets. Counts above 3 mm refer to independent requests on initially matched seams. The difference in counts cannot establish how many individual seams were damaged.

Among the 111 unseen signed contour targets, Free, Individual and Relative recovered ten, ten and twelve complete assignments respectively. Among the 34 earlier targets with unseen panel multigraphs all three recovered zero complete assignments. These subgroups overlap and are drawn from different parent sets. An unchanged graph limits the scope for improving correspondence by changing shape alone.

Relative meets the [criterion for projection](outline-projection.md). The improvement over Individual is one design and the interval spans zero. The evidence does not establish that learning the difference is more effective than supervising the same pair of outlines individually. The table precedes the final solver step.

[Initial scores and subgroups](../reports/outlines_scores.csv) · [paired changes](../reports/outlines_pairs.csv)

## Reproduction

Use a private output root following the [conditional planner](conditional-link-results.md). Pass the original input paths in order. Every stage takes `--first` for its pilot and then runs without this flag. The `receiver` and `vectors` arguments to training are parent directories with small and full subdirectories. The drawing stage takes their full fits. Only the grading and verification stages take the reference declarations.

```bash
set -euo pipefail
common=("$features" "$data" "$serial" "$plain" "$relations")
both() {
    nice -n18 "$py" -B "$@" --first
    nice -n18 "$py" -B "$@"
}
both scripts/train_relative_outlines.py "${common[@]}" "$receiver" "$vectors" "$root"
both scripts/draw_relative_outlines.py "${common[@]}" "$receiver/full" "$vectors/full" "$root"
both scripts/grade_relative_outlines.py "$paired" "$refs" "$root"
cmp "$root/grade_outlines/all/scores.csv" reports/outlines_scores.csv
cmp "$root/grade_outlines/all/pairs.csv" reports/outlines_pairs.csv
```

After verifying the gate, run `project_relative_outlines.py ROOT` and `verify_relative_outlines.py PAIRED REFS ROOT` in the same two stages. The latter also uses the sealed [assignment and rule checks](plan-rule-outcomes.md). Keep trained models, action streams, per-image coordinates, displacements and scoring evidence in the private experiment root.

## After projection

We [applied the same projection](outline-projection.md) to every drawing, reproducing the original solution and initial matching before independent rematching. Counts use all 500 images. Fixed and harmed count initially matched stitches that cross the 3 mm threshold in opposite directions. Each head has its own initial correspondence.

| Head | Fixed / harmed | Still over 3 mm | T2 | Verified | Joint success | Joint and exact | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | 56 / 6 | 1,196 | 181 | 115 | 60 | 46 | 80 | .740994 | .769419 |
| Individual | 45 / 7 | 1,204 | 182 | 115 | 59 | 44 | 77 | .741938 | .773423 |
| Relative | 51 / 3 | 1,225 | 182 | 116 | 59 | 45 | 77 | .741773 | .771584 |

Relative gained two verifications over Individual and lost one (+0.2 percentage points, paired image interval −0.4 to +1.0, signed graph interval −0.44 to +0.90). Both new verifications occurred among the six newly complete designs. One of those recovered all instructions and passed the method's own constraints. Among the five lost matches, one had previously succeeded jointly. The two methods have the same T2 success set.

Against Free, Relative gained three verifications and lost two. Two gains came from eleven new complete matches. The third occurred on a design that both heads matched completely. Only one new design achieved joint success, while two lost it (−0.2 points, cluster interval −0.89 to +0.43). Among 111 unseen contours the verification counts are seven, six and six respectively. Only Free achieved any joint successes with an exact graph in that subset, on one design. All heads had zero verified designs on the earlier 34 unseen multigraphs.

Retain Free. Relative falls short of the required joint count despite slightly higher mean IoU and F1 and fewer cut failures. Subsequent diagnostics examine [panel permutations](panel-swap-results.md) and [geometric losses](contour-proxy-results.md).

[Final scores](../reports/verified_outlines_scores.csv) · [paired contrasts](../reports/verified_outlines_pairs.csv) · [graph intervals](../reports/verified_outlines_clusters.csv) · [overlap](../reports/verified_outlines_overlap.csv) · [checks](check-plan-evidence.md)
