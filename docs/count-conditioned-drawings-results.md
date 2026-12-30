# S324. Anticipating the same commands adds one joint pass

[Protocol](count-conditioned-drawings.md) · [Raw and final scores](../reports/conditioned_count_scores.csv) · [Paired intervals](../reports/conditioned_count_pairs.csv) · [Mapping changes](../reports/conditioned_count_maps.csv) · [Decision](../reports/conditioned_count_gate.csv)

All 500 designs use the same Height-generated connectivity and the same Coupled weights. H uses the original Height commands and A uses the predicted global counts with the Height allocator. The first letter selects the commands for drawing the starting coordinates. The second selects the commands sent to the projector. Mode and Equal retain their original commands throughout. All six methods generated and projected all 500 designs. The maximum vertex L1 adjustment from each drawing to its own projection was 10 mm.

| Policy | Complete | Full rules | Self pass | T2 | Complete T2 | Verified | Joint | Cut failures | IoU | Stitch F1 | CD (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HH | 196 | 96 | 477 | 164 | 117 | 103 | 96 | 86 | .743566 | .761920 | 17.337 |
| HA | 196 | 99 | 321 | 164 | 116 | 104 | 98 | 83 | .742537 | .761035 | 17.339 |
| AH | 193 | 96 | 320 | 161 | 115 | 104 | 96 | 87 | .741885 | .762224 | 17.380 |
| AA | 193 | 99 | 478 | 168 | 117 | 105 | 99 | 86 | .742415 | .761362 | 18.580 |
| Mode | 186 | 92 | 479 | 150 | 110 | 102 | 92 | 73 | .736627 | .751770 | 18.169 |
| Equal | 192 | 41 | 480 | 231 | 102 | 100 | 41 | 90 | .730097 | .749824 | 17.966 |

Self pass asks whether the output obeys its own commands. Full rules requires complete reference correspondence and recovery of all independent instructions. Verification requires the independent seam and cut checks and stable matching. Joint requires verification, full rules and self pass. Unmatched seams fall back to equality in T2. The 231 T2 passes with Equal include 129 without complete matching.

## Timing and correspondence

The primary AA versus HA contrast gained one joint success and lost none (+0.20 percentage points, 95% interval 0 to +0.66 over 325 contour clusters). Verified also gained one. T2 gained six and lost two. Ten new cutting failures offset seven repairs. IoU changed by −.000122 and stitch F1 by +.000326. Mean contour distance increased by 1.241 mm. The joint interval touches zero and cutting failures increased. Both conditions violate the [advance criteria](count-conditioned-drawings.md). Retain the prior generator.

Changing only the drawing with H execution (AH versus HH) left joint passes unchanged. Against HH, HA gained two joint passes and AA gained three. Against Mode, AA gained seven with no losses (+1.40 points, +0.22 to +2.85), with 13 more cutting failures. Against Equal, AA gained 60 and lost two. Both commands changed together in these latter comparisons, so neither contrast isolates timing.

Commands changed on 212 designs and each was redrawn. Initial correspondence changed on 134. These contributed three newly complete matches, six lost matches and no joint changes. The one joint gain retained its original correspondence. On 111 unfamiliar contours the joint count stayed at five. On the nested 42 unfamiliar graphs it remained zero.

## Retrospective trace of the 157 new self passes

The [post hoc audit](../reports/conditioned_count_attribution.csv) counts the first failed condition on the AA solution. Cutting failures and displacement thresholds are separate overlapping diagnostics.

| Initial correspondence | New self passes | Incomplete | Wrong full program given complete match | Remaining verification failure | Joint |
|---|---:|---:|---:|---:|---:|
| Changed | 105 | 102 | 3 | 0 | 0 |
| Unchanged | 52 | 31 | 20 | 0 | 1 |

Every newly self-compliant design had a peak vertex L1 difference above 10 mm between the two initial drawings, including the one joint gain. The difference exceeded 50 mm on 128 and 100 mm on 70. The largest difference across all drawings was 309.639 mm. These distances compare two generator outputs before projection. They cannot be attributed to the bounded solver. Of the 157 gains, 48 failed the cut test, including all ten new cut failures.

All 99 complete correct programs on AA passed jointly. More projection iterations on these same starting correspondences and commands cannot raise that count. Of the other 401 designs, 307 lacked complete initial transfer and 94 had complete transfer with an incorrect program. [Target reordering](height-target-order-results.md) cautions against equating a missing match with a missing seam. Separate genuine structural errors from correspondence before training on such failures.

## Reproduction

Use [the S322 environment](count-transfer-results.md#reproduction) and [the original Coupled archive](corner-requests-results.md). For fresh drawings and grades, run each of the first two lines without flags, then with `--published`, `--full`, and `--full --published` in turn. With existing archives the last two lines verify hashes and reported aggregates and reproduce the retrospective split without rerunning optimization.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_count_conditioned "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_count_conditioned "$star" "$paired" "$refs" "$(sha256sum "$star/count_conditioned_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_assignment_studies "$star" grade 8f09896981d111a1c258445c2cf9f233900ebf9f62ea88224c2f2b3b594a5d00
taskset -c 27 "${cpu[@]}" -m experiments.structure.conditioned_attribution "$star" --published
```

Drawings f381d120, pilot 401fe41a, full 7d4883e9a3fcd9cc07b747f3c99c553eb01f9dc455ae77fe6cba747d69127e03. Grades fe3349ce, pilot 818ca304, full 8f09896981d111a1c258445c2cf9f233900ebf9f62ea88224c2f2b3b594a5d00. Retrospective trace a59bfaf1.
