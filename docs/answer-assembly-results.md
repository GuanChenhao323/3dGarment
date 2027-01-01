# S471. Four repaired programs and their simulated garments

[Protocol](answer-assembly.md) · [Code](../experiments/structure/tied_answer_xpbd.py) · [Paired outcomes](../reports/tied_answer_xpbd.csv) · [Sampling check](answer-transfer-results.md)

All nine CPU Warp simulations reached frame 239. None ended with every garment vertex below the lowest point of the procedural body. These observations concern four designs selected on improved 2D scores, with a single simulated response from an independent declaration. They cannot estimate the effect of this intervention on arbitrary images.

## Original meshes

HH uses the original predicted ratios. Tied AA uses the response at drawing and projection, with the predicted partners held fixed. We used the original placements and the same nominal 25 mm mesh spacing for both. Count triangle intersections after excluding pairs incident to a common virtual sewing node. Each row first compares AA with HH within a design, then takes the median of the four signed differences.

| Measurement | Lower | Equal | Higher | Median change |
|---|---:|---:|---:|---:|
| Initial intersections | 0 | 4 | 0 | 0 |
| Intersections at frame 40 | 0 | 0 | 4 | +23 |
| Intersections at frame 239 | 0 | 1 | 3 | +61 |
| Vertices inside body | 1 | 3 | 0 | 0 |
| Mean seam gap | 1 | 0 | 3 | +0.037 mm |
| Maximum seam gap | 2 | 0 | 2 | +0.341 mm |
| 95th percentile absolute strain | 1 | 0 | 3 | +2.95 percentage points |

The original total of 312 nonlocal intersecting triangle pairs increased to 544. Vertex counts also changed, from 6,374 in aggregate to 6,440. A triangle count is sensitive to the tessellation. It measures neither penetration depth nor the area of contact. An increase in the count after changing the drawing cannot be attributed to the declared ratio alone.

## Changing the mesh of one AA drawing

In the [threshold case](answer-transfer-results.md), increasing the number of segments per side of one seam from 22 to 30 restored the 3 mm check. We kept the projected curves, stitch identities and placement unchanged. The refined mesh had 3,027 vertices compared with 3,020. Final intersections decreased from 217 to 170. Mean seam gap increased from 6.244 to 7.450 mm, maximum gap from 91.594 to 99.083 mm, and the number of vertices inside the body from one to six. Neither drawing fell below the body. A tighter numerical residual on the rest boundary does not suffice to predict better assembly.

## Decision

Keep the independent reference tests and the original image-only study separate from these observations. The four improvements provide no support for fewer intersections on the original mesh. Stop expanding this response policy as a remedy for assembly. Maintaining panel identity and join coverage across unfamiliar designs remains an open generation problem. The frozen E1 protocol is unaffected.

## Reproduction

Use the [S469–470 private archives](answer-transfer-results.md#reproduction) on one CPU thread and the [same Warp environment](discordant-assembly-results.md#reproduction). The first command simulates the first pair. Its check reuses their trajectories. The full command checks the pilot before continuing. On existing archives both checks rebuild the meshes and recompute the outcomes from the saved trajectories. They do not claim bitwise reproducibility of fresh simulations. The solver caps each run at 240 frames or 300 seconds. No GPU is needed.

```bash
export CUDA_VISIBLE_DEVICES=""
run_stage experiments.structure.tied_answer_xpbd "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_tied_answer_xpbd.py tests/test_tied_xpbd_tables.py
```

Protocol d9acddf3, implementation 3e348d37, table 8c125e18. Pilot `7c217fb70389c2d9cf3094c2f5f111e1ecd7bd3601a82bbab974b4ec0034e630`, full `1a3da456b78347526a5301bbb641a233a218335127be572411a6e350d3f980e5`. The trajectories, private ranks and original drawings stay on the server.
