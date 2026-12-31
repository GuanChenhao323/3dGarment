# S438. More directed assignments left the same 78 verified programs

[Protocol](draft-role-projection.md) · [Scores](../reports/draft_projection_scores.csv) · [Paired changes](../reports/draft_projection_pairs.csv) · [Transitions](../reports/draft_projection_transitions.csv) · [Work](../reports/draft_projection_cost.csv)

This exploratory comparison follows the failed [S437 selection test](draft-role-graph-results.md). Each policy used the original raw Height output on each of 500 images. We computed 169 additional projections across the three policies after sharing identical requests on the same drawing. No generation, relation or solver failures occurred. The greatest per-vertex L1 displacement was 10 mm. There were 189 complete initial geometric correspondences. Raw issues no instructions.

| Policy | Verified | Commands | Self | Joint | T2 | Strict | Cut failures | IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0 | – | – | – | 0 | 0 | 81 | .74684 | .76614 | 17.816 |
| Equal | 69 | 40 | 127 | 36 | 98 | 71 | 76 | .74243 | .76877 | 17.492 |
| Mode | 84 | 92 | 135 | 74 | 105 | 86 | 73 | .74422 | .76402 | 16.833 |
| Height | 83 | 96 | 143 | 78 | 111 | 89 | 73 | .74451 | .76927 | 16.738 |
| Height + Graph | 83 | 97 | 151 | 78 | 112 | 89 | 74 | .74474 | .76947 | 16.732 |
| Height + Pair | 83 | 97 | 151 | 78 | 113 | 89 | 73 | .74478 | .76898 | 16.737 |
| Height + Proxy | 83 | 96 | 151 | 78 | 113 | 89 | 74 | .74463 | .76765 | 16.733 |

Commands tests every predicted instruction at the independently transferred initial map. Self tests the solved geometry against the emitted requests. Joint requires both and verification. Compared with Height, Graph fusion gained nine self passes and lost one. It passed verification and Joint on exactly the same images as Height. It corrected 4,686 previous faults and introduced 82, versus 4,612 and 85. Its mean IoU change was +.000229 (95% paired interval −.000271 to +.000796), and stitch F1 changed by +.000198 (−.002723 to +.003009). These differences do not establish a fidelity gain.

## Where the extra assignments went

On the signed test, Graph fusion increased the number of complete programs attainable by selecting numerical vectors with a reference from 189 to 204. The corresponding exact count went from 121 to 128. We used the S435 training vectors without mixing entries of a vector. Among 21 new directed successes, 19 admitted a signed numerical solution and nine an exact solution. The predicted medians recovered one and zero respectively. None of the 21 passed verification. Four of the five lost directed assignments previously admitted a signed numerical solution. Neither group supplied a T2 gain. The single new T2 success came from the 278 designs where neither method recovered the entire directed assignment.

On 111 unfamiliar contours T2 fell from three to two for Graph fusion. On the 42 unfamiliar graphs, both new directed successes admitted signed numerical programs but neither was selected. Graph fusion passed Joint on zero designs in each subset. We keep the original comparison and proceed with the registered [numerical test](draft-amounts.md). More compatible labels cannot resolve missing correspondence on their own.

![Directed assignments and projected outcomes](../paper/draft_projection.svg)

## Reproduction

Use the [S437](draft-role-graph-results.md#reproduction) environment and run_stage function with the S435 minimax dictionary. Keep the reference file outside the projection stage. The scoring archive records each projection or its reuse on the same drawing and the before and after transitions for every image.

```bash
run_stage experiments.structure.project_draft_roles "$ROOT"
run_stage experiments.structure.grade_draft_projection "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -p no:cacheprovider -q tests/test_draft_projection_tables.py
python -B paper/plot_draft_projection.py
```

Projection 5126f22a, receipt `7a8ae1c1f8e19e4edab56e5262640b3e82793183d60eece0481492cd9ef6f82c`. Scoring 1a1073ab, receipt `d12ca99010daf70c2b69a805a2df0c9c6671eab9ad4e0cb173974cb800ed07d5`.
