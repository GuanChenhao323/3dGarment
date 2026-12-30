# S376. Large errors dominate the squared loss

[Design](chord-influence.md) · [Influence](../reports/chord_influence.csv) · [Folds](../reports/chord_folds.csv) · [Holdout](../reports/chord_holdout.csv) · [Screen](../reports/chord_screen.csv)

## Where did the gain come from?

The two [ridge fits](exposed-chord-training.md) reproduced their archived weights exactly from 139 training images. The following changes sum over the 7,444 directed sewn edges in the predicted context, with the Exposed fit and the 10 mm forward cap. Error is measured before length allocation and panel closure. Negative totals indicate improvement.

| Original distance | Edges | Improved | Worsened | Over cap before clipping | Change in total distance (mm) | Change in total squared distance (mm²) |
|---|---:|---:|---:|---:|---:|---:|
| At most 10 mm |3,109|993|2,116|216|+5,180.191|+84,929|
| Over 10 through 50 mm |3,029|1,412|1,617|748|+1,201.436|+112,739|
| Over 50 mm |1,306|820|486|838|−2,475.487|−924,068|

The largest errors accounted for the entire drop in summed squared distance. Total distance grew by 3,906.140 mm, or 0.525 mm per edge. Both signs persisted before clipping and in the annotated context with its own fit. These bins use the original target error and are unavailable when generating from an image.

## Does lowering the influence of large errors help?

We placed all examples of each of 97 target contour structures together in one of five folds and cross-fitted only the additive corrections. Every held-out evaluation used the predicted plan and transported training commands. Each model's change in mean distance per garment is relative to the unmodified prediction.

| Fit | Edge mean (mm) | Garment mean (mm) | Edge RMS (mm) | Helped / hurt garments |
|---|---:|---:|---:|---:|
| Original |33.453|37.776|69.331|0 / 0|
| Ridge Teacher |34.278|38.591|69.200|31 / 108|
| Ridge Exposed |34.352|38.636|69.108|31 / 108|
| Huber Teacher |33.502|37.830|69.288|59 / 80|
| Huber Exposed |33.504|37.842|69.283|61 / 78|

Huber reduced the mean penalty of ridge Exposed, but both means remained above Original. Its RMS also exceeded that of ridge Exposed. The robust variant failed all four conditions for advancement. We stop this variant before development generation. The original encoder and decoder were already trained on the training split. This exercise concerns only the adapter, and cannot measure generalization of the complete generator or determine the effect on cutting or verification.

## Reproduction

Use the S375 training paths, S356 execution helpers and the sealed training fit. Local ranks and fold membership stay in the private study directory. The first command checks the original fit and creates the aggregate tables. The second checks them against the released tables.

```bash
fit=("$ft" "$data" "$serial" "$plain" "$relations" "$vectors/full" "$star")
run chord_influence "${fit[@]}" "$(receipt exposed_chord_fit)"
run chord_influence "${fit[@]}" "$(receipt exposed_chord_fit)" --published
python -B -m pytest -p no:cacheprovider -q tests/test_chord_influence*.py tests/test_train_exposed_chords.py
```

Receipt prefix b7d63aca. The synthetic tests verify exclusion of a whole fold, the vector cap and the analytic Huber solution for nine zero residuals and a single large residual.
