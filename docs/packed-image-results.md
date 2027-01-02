# S509. Image generation with one shared list of edges

[Registered design](packed-image-study.md) · [Totals](../reports/packed_image_scores.csv) · [Paired changes](../reports/packed_image_pairs.csv) · [Decision](../reports/packed_image_gate.csv)

## End-to-end predictions before solving

The two generators each emit a complete set of panels from the image features. All 500 outputs per arm compiled and parsed. We retain failures at each accuracy endpoint. A successful parse establishes that the representation can be read. It does not test self-intersection, accuracy of the continuous contours or sewability.

| Input and training arm | Correct edge total | Correct ordered panel lengths | Correct panel and stitch totals | Signed order | Exact discrete | Correct operations and donors | Complete program |
|---|---:|---:|---:|---:|---:|---:|---:|
| Image, Plain | 168 | 92 | 93 | 51 | 41 | 15 | 15 |
| Image, Program | 172 | 86 | 68 | 35 | 26 | 29 | 28 |
| Reference count, Plain | 500 | 119 | 83 | 45 | 43 | 15 | 15 |
| Reference count, Program | 500 | 106 | 66 | 33 | 28 | 28 | 27 |

Signed order requires the right sewn boundary order and physical flips under one correspondence, ignoring free edge subdivisions. Exact discrete includes the free edges. Complete requires signed order, correct operations and donors and all numerical deviations within 3 mm under one mapping. Plain assigns equality everywhere. Neither correct commands nor a correct discrete contour ensures that the generated coordinates realize those commands.

On the same 500 images, Program gained 13 complete programs and lost none relative to Plain. Its signed order improved on five images and regressed on 21. Net differences were +2.6 percentage points for complete programs and −3.2 points for signed order. Resampling 325 target contour groups 10,000 times with seed 1212 gave respective 95% intervals of [+0.19, +7.00] and [−6.48, −0.23] points. These are exploratory estimates for a single seed on a reused development set. The two models generated their own geometry and correspondences, so these differences do not isolate the effect of changing declarations on the same design.

For the 111 unfamiliar contours neither arm got the full ordered panel lengths or even the abstract panel multigraph right. Both had zero signed matches there and on the 42 new multigraphs. Plain and Program averaged 0.254 and 0.236 address-based stitch F1 overall, 0.081 and 0.082 on unfamiliar contours and 0.045 and 0.049 on new multigraphs. This diagnostic compares the two endpoint addresses without operand order or flip, using original panel and edge indices. It is sensitive to reindexing. An additional signed variant checks the flip. The reported port and end scores are F1 on sewn edge positions and panel-end indices respectively, including the last end.

## Model and inference

The [fit](../experiments/structure/fit_packed_image.py) shares a regional and cell feature encoder across edge positions. The image vector modulates learned embeddings for position from both ends and total list length. Each pair receives a dot product of two 16-dimensional projections scaled by 1/4 plus a learned signed-offset bias. The two cross-entropies over candidate endpoints train each direction of the match. The loss also includes edge count, end flags, ternary roles, flip, curve class and ten times the smooth L1 error on transformed coordinates. Program adds classification over equality and four directed operations and three times the smooth L1 error on log amount for non-equality targets. Plain never loads program labels. Both use the same seed, initial weights, batches and schedule with gradient clipping at 1.

The [decoder](../experiments/structure/draw_packed_image.py) segments the list and balances first and second operands, then assigns partners globally. Program predicts the rule at the original first operand and moves it to the predicted donor for transport through the S508 interface. Per-edge outputs include local vertex, curve parameters, panel center and placement. Centers and placements are averaged within predicted panels. Neither image-only run accepts reference counts or panels. The [independent scorer](../experiments/structure/grade_packed_image.py) verifies identical outputs wherever the inferred count was already right.

Supplying only the reference edge count gained one signed order and lost seven for Plain. It gained one and lost three for Program. Both fell short of the registered threshold for numerical solving and count-focused retraining. The [next comparison](packed-image-interventions.md) holds these models fixed and changes only discrete structural predictions.

## Reproduction

Use the server paths and environment in [the spacing replay](sewn-spacing-replay.md) through the definition of `paired`. The commands below verify existing full archives. To create a new archive, execute each stage first without flags, then with only `--published`, then only `--full` and finally both flags. Fit both arms before drawing and finish both drawing runs before grading. Keep the archive and all case records private.

```bash
for arm in plain program; do
  "${cpu[@]}" -m experiments.structure.fit_packed_image "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$HOME/sim_outputs/visual_a15c70a/features" "$arm" --full --published
done
"${cpu[@]}" -m experiments.structure.draw_packed_image "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$HOME/sim_outputs/visual_a15c70a/features" fbec56f671e5802278ea77712ef733c64d4c1ea4d079e33cb5ca350796b43073 c00f1ebe09c95288ab5dd651333715ca8cdbc8ef7170b950f65f0617ec0b20a3 --full --published
"${cpu[@]}" -m experiments.structure.draw_packed_image "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$HOME/sim_outputs/visual_a15c70a/features" fbec56f671e5802278ea77712ef733c64d4c1ea4d079e33cb5ca350796b43073 c00f1ebe09c95288ab5dd651333715ca8cdbc8ef7170b950f65f0617ec0b20a3 --diagnostic "$paired" "$refs" --full --published
"${cpu[@]}" -m experiments.structure.grade_packed_image "$star" "$paired" "$refs" 7fd7b7144866ec18c8c4e78ab5d05226d67a71ec86713928a70f738517cb5e22 5ddef517c704201b30af7634f936f07ce3c6b95b3400c05166a8e6c86416ab8f --full --published
```

Full score receipt `ef880abcc66c7d45a6078106e097d50ddf823cb6b86f01397b4561031c94a913`. The training and drawing receipts are the positional arguments of the next stage.
