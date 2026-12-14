# Can a local seam neighborhood recover missing ease?

The [contact-guided generator](contact-guidance.md) produced 77 verified garments on 388 development images. Only 41 also recovered and satisfied every reference instruction at the 3 mm criterion. Here we ask how much of that difference a non-gather reader can resolve. All 18 empty generations count as failures. These images were used during development.

## Fixed inputs and prediction

Every arm keeps the chosen anonymous stream, the early learned closure, and every predicted gather with its original direction and ratio. At a predicted equality we may insert a directed ease allowance. No development reference goes to [prediction](../scripts/draw_local_ease.py).

* **Original** keeps the existing decisions.
* **Lookup** uses the [prior full-stream lookup with a local fallback](ease-completion.md).
* **Program** uses local votes from procedural declarations on the same 10,000 training patterns.
* **Geometry** uses the same neighborhood reader with labels inferred from training lengths. This also changes which examples count as training gathers and are removed from the vote.
* **Excluded** drops program votes from all training drawings with the same signed cyclic seam graph as the generated drawing after collapsing each free boundary run to one edge. This exclusion applies only to the reader. The upstream generator saw the full training set.

The [reader](../scripts/local_ease_graph.py) distinguishes unpaired edges, seam orientation and within-panel seams. At each of four rounds it hashes the current edge state together with the preceding, following and paired states in that order. At a stitch, sort the two endpoint hashes and express donor direction in this order. Skip indistinguishable sides. Use the deepest available descriptor with at least five non-gather observations. Count votes for equality and each ease direction. Keep equality if no direction wins outright, including a tie or inadequate support. Use the winning direction's median log(1 + allowance), transformed back to a fraction and clipped to [0, 0.5]. Restore the original address order before projection.

## Scoring

**Attach** reads the changed instructions against the previous solved drawing. **Execute** solves from the common closed drawing with a total per-vertex L1 movement budget of 10 mm. Each design retains its original pre-solve address correspondence. [Independent grading](../scripts/grade_local_ease.py) also checks stability, geometry and T2 after projection. The instruction test checks direction and compares the predicted upper bound on ease against the independent bound using the reference receiver length. Full recovery requires every reference and generated stitch to match. The final intersection requires full recovery, independent verification and satisfaction of every predicted instruction. Equality is allowed by ease, so this last outcome can change even when the drawing stays identical.

## Results

Among the 77 verified drawings, **all 36** missing a complete program had correct equality and gather requests on the corresponding reference seams. All 36 failed on ease. Among the 12 additional compatible contact graphs found by the earlier search, four matched every seam and three passed verification. The program reader restored all three of those programs.

| Reader | Predicted ease seams | Correct ease seams out of 800 | T2 passes | Verified | Final intersection | Gains / losses vs original |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 129 | 77 | 41 | 0 / 0 |
| Lookup | 591 | 206 | 128 | 77 | 58 | 18 / 1 |
| Program | 470 | 228 | 129 | 77 | 58 | 18 / 1 |
| Geometry | 804 | 185 | 129 | 77 | 39 | 12 / 14 |
| Excluded | 441 | 206 | 129 | 77 | 53 | 16 / 4 |

The [scores](../reports/local_ease_scores.csv) show the Execute outcomes above. Attach already reaches the same final counts. Across all arms the verified designs are unchanged. Program closes 18 of the 36 gaps and breaks one previous success. In the remaining 18, 15 still miss ease and three mislabel equality. The [paired comparisons](../reports/local_ease_pairs.csv) show one win and one loss for Program versus Lookup, and 19 wins without a loss versus Geometry. These comparisons reuse development images. The difference against Geometry concerns this particular length rule and its training filter.

Reprojection with Program leaves one more matched seam outside the tolerance (699 versus 698). It repairs 16 instead of 17 pre-existing violations and introduces zero. Mean panel IoU moves from 0.668052 to 0.668056 and stitch F1 from 0.678649 to 0.678668. The evidence supports better recovery of allowances. It provides no improvement in garment verification.

Two tests distinguish reader transfer from generator coverage. Excluding the predicted graph from the vote retains 53 successes. Of 49 drawings whose collapsed signed graph already had no training match, **none** had a complete reference correspondence. On the separate stratum of 76 unseen target topologies, only one fully matched and verified, both before and after Program. Changing the declaration after closure cannot restore a missing stitch. The primary comparison should keep independently generated pairing and count all failures.

## Replay

Continue from [contact guidance](contact-guidance.md#replay), retaining the shell arrays, environment and run_stages function. Use a fresh private directory E under the server home.

```bash
for stage in small first all; do
    nice -n19 "$PY" -B scripts/draw_local_ease.py "${args[1]}" "$Z/draw" "$Y/draw" "$E/draw" "$stage"
done
run_stages scripts/grade_local_ease.py "${common[@]}" "$Y/grades" "$Y/plans" "$Y/final" "$E/draw" "$E/grades"
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{local_ease_graph,local_ease_tables}.py
```

The small run uses 128 training designs and eight development images. The first run repeats those images with all training votes. The full run reuses the eight sealed predictions and scores. Only aggregate tables leave the server.
