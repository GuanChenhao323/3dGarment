# A later first intersection rarely lasts a full frame at comparable seam separation

[Decision](edge-prefix.md) · [Online replay](../experiments/assembly/edge_prefix.py) · [Counts](../reports/edge_prefix.csv) · [Matched single step](edge-substep-results.md)

When given the time of the failing substep, projection left five of six source garments clear at its end. With that time hidden, we tested every integration update from the start of sewing until the first substep ending with a nonlocal intersection. Each method then completed all remaining frames with the original solver. We checked the original 40 frames of every garment against the prior CPU archive. No intervention used a later position to choose a contact. This test uses source patterns with a body at 25 mm, before gravity.

| Across six garments | Original | Restore endpoints | Project edges |
| --- | ---: | ---: | ---: |
| Sum of clear substeps before first failure | 289 | 324 | 340 |
| Earlier / unchanged / delayed by 1–9 / delayed by at least 10 | 0 / 6 / 0 / 0 | 0 / 1 / 3 / 2 | 0 / 1 / 3 / 2 |
| Delayed by at least 10 with acceptable seam separation | 0 | 1 | 1 |
| Intersecting frame ends out of 240 | 167 | 144 | 160 |
| Garments intersecting at frame 39 | 4 | 3 | 4 |
| Intersecting face pairs at frame 39 | 409 | 283 | 381 |

All garments failed within the 400 substeps. Each intervention moved vertices on five garments. Neither caused an earlier first failure. Of the two designs delayed by at least one frame in each arm, one exceeded the 0.1 mm allowance on the increase in mean seam separation at frame 39. The largest increases were 0.559 mm for restoration and 0.108 mm for projection. We retained the original tolerance. The number of affected frames fell more under restoration, even though projection delayed the first failure by more substeps in total.

At the first failed substep on each run, we checked whether the terminal face pairs were present immediately after the integrated update and any intervention. In the original arm 10 of 14 were present. After restoration none of 15 were present, and after projection none of 16 were present. These pairs appeared during later updates in those substeps. This comparison tests endpoint states. It cannot exclude a transient impact or identify the exact intervening operation.

**Decision.** Both methods fell short of the required three designs. Stop changes confined to integration. Keep the production solver unchanged. Lower pair counts on related trajectories are descriptive and do not establish successful assembly or distinguish paper pattern generators.

## Replay

Use the CPU paths and environment of the [source trace](assembly-substeps-results.md), retaining the predecessor archives. On a fresh run pass `--first` and then no flag. To regenerate and compare the sealed records run

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_edge_prefix.py tests/test_edge_prefix_reports.py
"${cpu[@]}" -m experiments.assembly.edge_prefix "$val" "$addr" "$refs" "$star" --published
```

Archive SHA-256 for the first design is `8f71d30e0a376a06128883a3e42fbae350ef7d7ac2bfc89c8f93d9a69bd4ec1c`. The complete study is `b14f494e5721e69685374499a3e5463ea0f4b33c325fff2b8e19e4c236e3ec3c`.
