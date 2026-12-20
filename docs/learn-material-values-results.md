# Two learned values change which programs are correct

[Protocol](learn-material-values.md) · [Generated results](../reports/slotlearn_counts.csv) · [Paired changes](../reports/slotlearn_pairs.csv) · [Gate](../reports/slotlearn_gate.csv) · [Supplied layouts](../reports/slotlearntrain_counts.csv) · [Internal pairs](../reports/slotlearntrain_pairs.csv)

On the 500 development images the adaptive reader predicted two typed values at most and assigned each to any number of compatible seams. It recovered five complete programs that selection from the same two original offers missed and lost five that selection recovered. **Both finished at 115.** The 95% interval for the paired difference resampling 325 target contour groups was −1.19 to +1.27 percentage points. The drawing test did not qualify.

## Generated first proposal

| Reader | Types | With donor | Complete | Reassign numbers | Reassign roles and numbers |
|---|---:|---:|---:|---:|---:|
| Ordinal lookup | 174 | 168 | 110 | 114 | 118 |
| Compatible port transfer | 191 | 174 | 107 | 110 | 118 |
| Select, existing offers | 184 | 175 | 115 | 117 | 118 |
| Two gathers | 186 | 180 | 114 | 121 | 124 |
| One per type | 184 | 175 | 113 | 123 | 127 |
| Adaptive | 189 | 180 | 115 | 126 | 129 |
| Independent grid | 189 | 180 | 115 | 126 | 130 |
| Frequency | 176 | 171 | 116 | 122 | 125 |
| Rotated image features | 177 | 172 | 110 | 120 | 124 |

All rows include the 199 images with no compatible signed order. The first three tests use one signed cyclic correspondence per level on the first Joint proposal. The last two columns permit the reference to reassign the original offers and a method's selected new values. The first of these columns keeps the method's predicted roles fixed. Even for Ordinal, this diagnostic grants access to compatible Port values. The separate [two-value capacity](two-material-values-results.md) of 189 grants reference choice of the values themselves. None of these last three comparisons is autonomous recovery.

Adaptive assigned 689 new values across 2,070 stitches. In 308 images at least one value served multiple seams. The 3,785 supported positions are those with at least one directed offer and sufficient training examples. The other positions kept Ordinal, including equality-only pairs. Adaptive had eight gains and three losses against Ordinal. It exceeded both fixed type allocations by one or two designs, with both intervals including zero, and trailed Frequency by one. The unlimited grid produced identical full outcomes on every design. Neither extra candidate capacity nor same-image conditioning demonstrated a reliable advantage over the simpler controls. Adaptive yielded three complete programs on 111 unfamiliar contours and none on 42 novel graphs.

Of 11 newly coverable images compared with reference selection between original offers, Adaptive recovered five. It missed six even though its own roles allowed complete recovery with reassigned numbers. Of five images lost against Select, three still admitted all the numbers with the adaptive roles and two had lost a required role. The protocol directs us to [test assignment](material-slot-acceptance.md) before adding more predicted values. In aggregate 11 of the 14 gaps between 129 and 115 are still reachable at the predicted roles. The larger 60-design gap from 129 to 189 concerns the supplied numbers.

## Supplied layouts from training only

Fit on 8,000 programs with 241,811 instructions and 3,284 address keys with enough observations, then predict on the remaining 2,000 training layouts with 59,851 stitches. These queries supply the reference topology and use only the original Ordinal role. The independent image feature cache predates this split. Ordinal recovered 498 complete instruction sets. Adaptive recovered 507 (17 gains and eight losses), Frequency 515, Rotation 495 and one value per type 508. With an answer assigning the adaptive numbers to the given roles, the count was 534. This study is separate from the 2,000 reserved images.

## Reproduction

Prediction revision f5705d9c and grade revision 3c9e6a21. Use the private feature path bound to the frozen projection, material command paths from the [two-value test](two-material-values-results.md), and the repository, scripts and GarmentCode on PYTHONPATH. Use one CPU thread. Set features to the directory with the projected feature receipt starting 2b042d32. Run each line with `--first`, then without it, then with `--published`. Finish predictions on a split before grading.

```sh
python -B experiments/structure/predict_material_slots.py "$star" "$paired" "$features" smoke
python -B experiments/structure/grade_material_slots.py "$star" "$paired" "$features" smoke
python -B experiments/structure/predict_material_slots.py "$star" "$paired" "$features" train
python -B experiments/structure/grade_material_slots.py "$star" "$paired" "$features" train
python -B experiments/structure/predict_material_slots.py "$star" "$paired" "$features" development
python -B experiments/structure/grade_material_slots.py "$star" "$paired" "$features" development --refs "$refs"
```

Prediction and grade receipts start with 2d1c8ccb and 470b1700 for smoke, c30081df and 3df1369e for train, ddd95a91 and c1fcae84 for development. On development all 301,662 training instructions contributed to the original lookup, with 3,587 address keys eligible for conditional scoring. The predictor reproduced all 500 original command lists and the grader reproduced all original and Port Whole levels.
