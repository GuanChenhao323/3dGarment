# More complete assignments did not improve independent verification

[Training and decision criteria](curve-assignment-training.md) · [Training stability](centroid-results.md) · [Loss derivation](../paper/incidence_loss.md)

Each model generated panel coordinates on the same 500 development images with fixed Joint plans and Separate instructions. Shape adds a sampled contour distance to Free. Graph adds the excess cost of preserving the sewing multigraph under panel reassignment. The independent evaluator did not use the training assignments. The first 16 designs replayed during the full run. Free reproduced the earlier [projection results](../reports/verified_outlines_scores.csv) and every arm returned all 500 designs with no generation rejection, instruction rejection or solver failure.

| Model | Complete matches | Verified | Joint success | T2 | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 115 | 60 | 181 | 80 | .740994 | .769419 |
| Shape | 187 | 117 | 60 | 183 | 82 | .739998 | .766015 |
| Graph | 191 | 117 | 61 | 183 | 85 | .739515 | .772445 |

**Keep Free as the control.** Graph failed the predeclared selection criteria. It did not verify more designs than Shape. Compared with Free, it increased cutting failures by five and reduced mean panel IoU by .001479 (paired 95% interval −.002423 to −.000557). Graph gained four verifications and lost two against Free, a difference of +0.4 percentage points (−0.6 to +1.4). These data have supported repeated development decisions.

## What the assignment term changed

Graph gained eight complete assignments and lost four against Shape, a difference of +0.8 percentage points. The paired 95% interval was −0.6 to +2.2 by design and −0.54 to +2.22 by signed target graph. Only three of the eight gains verified. Two verification losses came from the four lost assignments and a third occurred despite complete matches under both methods. This leaves three verification gains and three losses (0.0 points, paired interval −1.0 to +1.0). Joint success gained two and lost one. The T2 decisions were identical on every input.

The [original conflict categories](edge-assignment-results.md) give a second check. Among 103 initial Free failures at panel assignment, Shape recovered eight complete matches and Graph seven. They verified three and two respectively. Among 28 edge-level conflicts, Shape recovered one complete match and Graph four. Of the 184 originally complete cases, Shape retained 177 and Graph 179. Both recovered the one tie. These data offer little support for attributing the aggregate difference to resolution of the intended panel conflicts.

All three arms verified seven designs on the 111 unseen signed contours. None produced a complete match on the earlier 34 targets with novel multigraphs. The training penalty leaves both the image planner and numerical requests fixed at inference. Changing its centering rule is a [separate comparison](bounded-centers.md).

## Before and after the final solver

All methods used two closure steps and the same final 10 mm per-vertex L1 projection budget. At the initial closed drawing, Free, Shape and Graph respectively had 1,246, 1,214 and 1,244 matched violations. Projection removed 56, 40 and 44 and introduced six, six and five. The resulting totals were 1,196, 1,180 and 1,205. The matched counts differ across models, so raw violation totals cannot rank them. All 500 designs contribute to the table above.

[Scores](../reports/curve_assignment_scores.csv) · [pairs](../reports/curve_assignment_pairs.csv) · [cluster intervals](../reports/curve_assignment_clusters.csv) · [overlap](../reports/curve_assignment_overlap.csv) · [initial](../reports/curve_assignment_initial.csv) · [conflict transitions](../reports/curve_assignment_transitions.csv) · [reproduction](../paper/reproduction.md#applying-the-predeclared-decisions)
