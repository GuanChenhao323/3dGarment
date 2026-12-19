# Fine shading did not reduce omissions on unfamiliar panel graphs

[Protocol](spatial-panels.md) · [Roster counts](../reports/spatial_rosters.csv) · [Program scores](../reports/spatial_scores.csv) · [Paired changes](../reports/spatial_effects.csv)

Both arms used the same 10,000 training images, 301,662 training stitches, operation targets, seed 1212, initial parameters and 18 training orders. Coarse and Fine had identical network shapes. Both saw the same projected image and coarse spatial maps. Fine also used six additional channels of local brightness differences. Rotate uses the Fine network with just these six channels from an image 250 ranks away. Original is the archived Typed model. Only Coarse versus Fine controls the architecture and training budget.

## The primary test

The 42 targets with training-unseen panel graphs contain 828 named panel instances. Before decoding we counted a panel as present if the sum of its nonempty mask probabilities exceeded one half. After decoding the selected edges must admit a feasible pairing. Panel names matter in this table.

| Decision | Local missing | Local extra | Exact sets before → after | Final missing | Final extra |
|---|---:|---:|---:|---:|---:|
| Original | 80 | 34 | 16 → 19 | 72 | 34 |
| Coarse | 63 | 33 | 16 → 18 | 66 | 25 |
| Fine | 67 | 35 | 17 → 21 | 66 | 32 |
| Rotate | 57 | 36 | 19 → 19 | 61 | 31 |

Compared with Coarse, Fine saved five local omissions across four designs and added nine across four others. The sum of missing and extra increased from 96 to 102. The aligned fine channels also left ten more omissions than the rotated channels. Rotating one part of an input can create an implausible combination, so this single shift does not measure the intrinsic information in shading. Fine produced three more exact final sets than Coarse while leaving the same total number of missing panels. The set count gives the same weight to all incorrect sets.

## What reached the complete drawing plan?

All four conditions yielded 500 valid discrete plans. The graph test allows panel renaming. The final column requires one consistent ordered alignment with the correct operation, direction and amount at each seam. Groups overlap.

| Designs | Decision | Both counts | Graph | Order and flip | Exact contour | Complete ordered request |
|---|---|---:|---:|---:|---:|---:|
| 500 | Original | 319 | 308 | 296 | 180 | 113 |
| 500 | Coarse | 324 | 313 | 303 | 176 | 116 |
| 500 | Fine | 325 | 315 | 303 | 191 | 108 |
| 500 | Rotate | 328 | 320 | 309 | 193 | 109 |
| 111 unfamiliar contours | Original | 34 | 29 | 24 | 5 | 2 |
| 111 | Coarse | 35 | 30 | 27 | 5 | 5 |
| 111 | Fine | 30 | 25 | 20 | 5 | 2 |
| 111 | Rotate | 33 | 28 | 23 | 5 | 2 |
| 42 unfamiliar panel graphs | Original | 6 | 5 | 4 | 3 | 0 |
| 42 | Coarse | 5 | 2 | 2 | 1 | 0 |
| 42 | Fine | 6 | 4 | 3 | 3 | 0 |
| 42 | Rotate | 7 | 5 | 4 | 3 | 0 |

Across 500 images Fine reduced the local omission total from 288 to 270 relative to Coarse. It gained 26 graphs and lost 24. For complete ordered requests it gained one and lost nine. The 42-design result went against the planned local improvement and remained below Original on graph recovery. We discontinue the fine-channel intervention before continuous drawing or a larger supervision comparison. This study cannot establish that a single image lacks useful information about panel structure.

In the roster file the rotation column applies an additional half-cohort shift to *all* already computed panel scores. The Rotate treatment in the tables above instead uses its own unshifted local predictions. Paired gains and losses for error counts sum the magnitudes of within-design changes. Better and worse count the corresponding designs.

## Reproduction

Use the [Typed study paths and twice helper](typed-links-results.md#replay), the existing [interval grades](interval-drawings-results.md#reproduction) and the [band cache](fold-bands.md) with receipt e72589d9. Keep all artifacts private. The validation command reads only rendered features and the training metadata for prediction. The separate grade command uses references. Training, planning and grading pilot/full receipts respectively start 5cb7b2a6/a7820137, 6bb8292d/6f5bc8ac and 1d3e2e6b/181a55c9.

```bash
bands="$v/plain_fb1ddfe/transfer_e1629c4/vertex_d795ce8/receiver_7aedf34/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a/vectors_81af82e1/signed_a9dc136e/probe_06e4b0f0/bands_ce25f77e/out"
twice scripts/train_spatial_panels.py "${d[@]}" "$paired" "$star" "$bands"
twice scripts/plan_spatial_panels.py "${d[@]}" "$star" "$bands"
twice scripts/grade_spatial_panels.py "$star" "$paired" "$refs"
```

On sealed results, use the last two commands once each with `--replay` and `--published` respectively. The planner pins the original full training receipt. A different checkpoint serialization needs its own verified receipt before reuse.
