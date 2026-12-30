# What changed on the same seams?

[Protocol](fixed-operation-requests.md) · [Scorer](../experiments/structure/fixed_operation_requests.py) · [Initial reference matches](../reports/fixed_operation_requests.csv) · [Transitions](../reports/fixed_operation_pairs.csv) · [Decision](../reports/fixed_operation_gate.csv)

## Keep the reference, even if rematching would lose it

For each of the 500 [redrawing inputs](operation-contours-results.md), we replicated Free's independent grade and kept its stitch addresses and transferred requests. The proposals contained 13,979 stitches for 14,266 reference stitches. Free matched 10,095 of them on 498 images. The remaining 4,171 reference stitches could not be graded at a fixed address. We kept both images without matches in the design population. Only the 191 fully matched images could receive credit for passing every seam. No arm used a projection. This is a diagnostic on the initial proposals.

Each request passed if the residual under its original reference operation, direction and amount was at most 3 mm. Gains and losses below describe Operation relative to the row. The last column counts initially complete designs passing all fixed seams, with no cutting condition. [S404](operation-contours-results.md) instead rematches, then checks both cutting and lengths for its clean count.

| Drawing | Pass /10,095 | Gains | Losses | Pass on complete /3,453 | Whole /500 |
|---|---:|---:|---:|---:|---:|
| Free | 3,334 | 1,801 | 786 | 1,289 | 0 |
| Image | 4,387 | 633 | 671 | 1,704 | 2 |
| Operation | 4,349 | — | — | 1,693 | 3 |
| Mode | 4,330 | 359 | 340 | 1,639 | 3 |
| Displaced | 3,968 | 949 | 568 | 1,628 | 3 |

The 1,015 additional passes over Free remain when the matched addresses are held fixed. Uniform image neighbors improved more. Operation trailed Image by 38 requests overall, and by 11 on the initially complete drawings. Among the 498 designs with any matches it improved the number of passing requests on 142 and reduced it on 155, with 201 ties. Individual stitches from the same garment are dependent. These are paired counts, without a significance claim.

| Reference kind | Requests | Image | Operation | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 8,110 | 3,868 | 3,823 | 484 | 529 | −45 |
| Ease | 756 | 374 | 360 | 64 | 78 | −14 |
| Gather | 1,229 | 145 | 166 | 85 | 64 | +21 |

## Correct labels help locally but the net difference is small

The next comparison replaces the predicted Aligned categories with the Mode lookup in the neighbor weights, leaving the image and candidates fixed. Agreement and correctness in this partition refer to the operation and donor side. Numerical amounts still determine the independent grade. Agreement includes shared errors.

| Label comparison | Requests | Mode | Operation | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|---:|
| Agree | 9,187 | 4,143 | 4,160 | 272 | 255 | +17 |
| Only Aligned correct | 541 | 80 | 126 | 68 | 22 | +46 |
| Only Mode correct | 238 | 74 | 40 | 8 | 42 | −34 |
| Disagree, both incorrect | 129 | 33 | 23 | 11 | 21 | −10 |

On the 908 disagreements, the net difference was just two passes. Seventeen of the 19 net gains came from addresses where the commands agreed. The model chooses weights using every sewn position on a panel. A different label elsewhere can therefore move both endpoints of a seam whose label stayed fixed. These differences do not identify the effect of editing one label.

**Decision.** Operation failed the required advantage over Image. Do not pursue panel-wide categorical reweighting alone. Any successor should isolate movement at the intended seam and explicitly measure distortion on other seams of those panels. The predicted category alone gives no quantitative length target. The result does not test a generator that uses the numerical request during drawing, or resolve the reserved 8B comparison.

## Reproduction

Use the same private paths as the [redrawing study](operation-contours-results.md#reproduction), after sealing the original grades. The program verifies the blind drawing receipt and checks the Free grade for each input. It records the failed address indices in the private archive.

```bash
set -e
sealed=$(sha256sum "$ROOT/grade_slot_operation_contours/all/done.json" | cut -d" " -f1)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.fixed_operation_requests "$ROOT" "$PAIRED" "$REFS" "$sealed" $phase
done
```

Use `--full --published` for an independent replay of the sealed population. The full receipt is `b8968d01bc815948aa6be77cf036f4437e596abe761e2cee12e27a6fcc4324aa`.
