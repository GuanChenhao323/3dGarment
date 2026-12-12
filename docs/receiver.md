# Can a shared receiver length help draw gathered edges?

This development experiment follows the [projected vertex baseline](reachable-vertex.md#which-nonmodal-designs-are-geometrically-attainable). In the baseline, 21 of the 57 fully matched designs with a nonmodal gather admitted all reference constraints within 10 mm. Adding predicted program constraints left one feasible design. We examine whether an explicit common scale helps the coordinates and the requested amount agree.

## Controlled change

Both networks use the same frozen image-to-action decoder and program classifier. For each stitched pair the new head reads the four endpoint states and predicted local Cartesian coordinates in their transformed units. It runs twice, swapping the two edges. One evaluation treats the first edge as the donor. It predicts log receiver length relative to 120 mm and log gather ratio. Adding the two gives the log donor length on that scale. At inference the classifier chooses the type and side. The minimum ratio is the existing gather floor.

The independent vertex network receives its original features. The shared network uses the seven previously empty relation channels for each incident edge. These carry both predicted gather-side probabilities and their products with the predicted log lengths and amounts. Both incident vertices receive the message. Gradients from coordinate and metric losses can enter the readout through this route. The arm contrast includes the probability channels and gradient coupling. It cannot identify a causal contribution from the length channel alone.

Training uses 10,000 designs, 18 epochs and 301,662 stitches per epoch. Each arm keeps the previous position and direct residual losses. Both add 0.25 times the sum of two smooth L1 losses on true gathers, selecting the annotated direction only for supervision. The transition widths are 0.1 for log receiver length and 0.05 for log ratio. We integrate receiver length on the training curves. Of 224 zero-length straight training edges, 76 were free and 148 had equality labels. None entered a logarithm. Both arms retain every design. Separate gradient clipping preserves the independent coordinate update. Its maximum absolute weight difference from the archived direct head was zero.

For both generated drawings we apply equality, the original program, its constant 1.10 intervention and each of the two new ratio heads. The same solver uses a 10 mm vertex budget. Predicted ease still falls back to equality. Every new rule policy keeps the original predicted roles. The shared drawing can use soft rule predictions even under equality projection. The independent drawing provides the cleaner control for the contribution of explicit relations at projection.

## Correct topology and shifted images

The [privileged diagnostic](../reports/receiver_context_500.csv) uses the true anonymous action sequence. Removing relation labels gives the identical sequence. The readouts see neither target coordinates nor reference ratios. They predict both directions. At grading time we look up the known direction for each true gather. We also check whether the classifier correctly identified the type and side. A negative control replaces each image with its predecessor in the frozen order and wraps the first to the last.

All 500 validation patterns have 14,266 stitches including within-panel joins. A separate cross-panel-only study used 12,022. The 2,592 gathers here include 129 with the training mode 1.10. We compare the other 2,463 across 303 designs. For reference donor length D and ratios r and r̂, the discrepancy in requested receiver length is D |1/r − 1/r̂|. This tests amount alone. The direct receiver prediction has a separate absolute error against the cut receiver length.

| Input and head | Correct type and side | Within 3 mm given side | Both | Mean discrepancy (mm) | Receiver MAE (mm) |
|---|---:|---:|---:|---:|---:|
| Correct image, constant 1.10 | 1,949 | 154 | 68 | 63.783 | — |
| Correct image, original program | 1,949 | 447 | 328 | 26.423 | — |
| Correct image, independent | 1,949 | 456 | 327 | 25.235 | 29.255 |
| Correct image, shared | 1,949 | 465 | 341 | 25.297 | 29.205 |
| Shifted image, shared | 1,301 | 381 | 186 | 37.597 | 76.109 |

The [paired intervals](../reports/receiver_context_paired_500.csv) resample the contributing designs 10,000 times, retaining every seam in each sampled design. The estimand is the per-seam mean. Proportions use parts per million in the CSV. Distances use micrometres. Aligned images improve the shared head's within-tolerance rate by 3.41 percentage points (95% interval 0.68 to 6.14). The joint rate for type, side and amount improves by 6.29 points (3.91 to 8.71). At aligned images the shared versus independent difference in this joint rate is 0.57 points (−0.04 to 1.21). The latter interval includes zero.

For 213 of the 2,463 joins, the target geometry itself differs from the declared receiver request by more than 3 mm after rounding the residual to micrometres. Restricting this sensitivity check to the other 2,250 changes the shared versus independent joint difference to 0.53 percentage points (−0.13 to 1.21). All joins stay in the primary diagnostic. The reference geometry and declaration are distinct targets. Improved topology alone would still leave substantial amount errors on this model. These are input interventions and cannot be counted as generated designs.

## Reproduction

Use the paths, interpreter, pinned projected data, `args`, `PAIR`, `REF` and `Q` from [the transfer experiment](reachable-vertex.md). Use fresh output paths under the private home directory. Keep all artifacts there. A small training run uses 128 samples for two epochs. Its eight prediction cases use the same development prefixes as the full run. Each full score validates the sealed inputs again.

```bash
Rcv="$Q/receiver"
for split in small full; do
  flags=()
  if [[ "$split" == small ]]; then flags=(--small); fi
  d="$Rcv/$split"
  "${py[@]}" scripts/train_receiver.py "${args[@]}" "$d/fit" "${flags[@]}"
  for flag in --first ""; do
    if [[ "$split" == small && -z "$flag" ]]; then continue; fi
    "${py[@]}" scripts/predict_receiver.py "${args[@]}" "$Q/full/decode/blind" "$Q/full/draw" "$d/fit" "$d/draw" $flag
    "${py[@]}" scripts/grade_receiver.py "$PAIR" "$REF" "$d/draw" "$Q/full/grade" "$d/grade" $flag
  done
done
for flag in --first ""; do
  "${py[@]}" scripts/probe_receiver_context.py "${args[@]}" "$PAIR" "$Rcv/full/fit" "$Rcv/probe" $flag
done
"${py[@]}" scripts/compare_receiver_context.py "$Rcv/probe" "$Rcv/context_paired"
```

Optional precomputation with `--through N` stores only private per-case grades before all predictions have finished. It produces no final table. The ordinary scoring command checks each cached row against the complete prediction archive. Up to four low-priority CPU workers can process these private cases. They receive records from one reader. They never scan the shared datasets.
