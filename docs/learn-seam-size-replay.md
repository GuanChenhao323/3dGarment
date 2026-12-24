# Reproducing the seam size test

[Registered criteria](learn-seam-size.md) · [Fit](../experiments/structure/learn_seam_size.py) · [Drawing](../experiments/structure/draw_seam_size.py) · [Grade](../experiments/structure/grade_seam_size.py)

Use the [original paths and environment](sewn-spacing-replay.md) through the definition of `vectors` on the research server. The archived studies under `star` and the original training cache must be available. The following commands assume a fresh S211 output directory. Keep all private inputs, weights and case files on the server. A successful second small fit compares all tensors with the first and writes a receipt required by the full fit. An existing full fit can be read directly at drawing time.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_learn_seam_size.py tests/test_draw_seam_size.py tests/test_grade_seam_size.py
for part in small small full;do
 extra=()
 if [[ "$part" == small ]];then extra=(--small);fi
 taskset -c 27 "${cpu[@]}" -m experiments.structure.learn_seam_size "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/$part" "$vectors/$part" "$star" "${extra[@]}"
 date
done
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_seam_size "$ft" "$data" "$serial" "$plain" "$vectors/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_seam_size "$star" "$paired" "$refs" "$(sha256sum "$star/draw_seam_size/all/done.json"|cut -d' ' -f1)"
```

The small training receipt is `4fe5fd7223efac7a1125da5868751c0783bae2aab32424063d2cf10c6104e063`. Both pilots used 128 designs and 3,971 sewn pairs per epoch. The training cache provides teacher-forced paths. Only the generated actions and predicted features are available to the four drawing arms. Append `--published` to the drawing and grading commands to compare against existing archives and public tables after publication.

The counts table reports medians across eligible images in millimetres. Goal and Drawn first take the mean absolute error in the pair norm across all stitches of each image. RMS measures both endpoints of each sewn edge after a rigid fit per panel. Invalid drawings carry infinite errors. Each paired count difference uses the full population of the row as denominator. All subgroup counts come from the same 500 images.

The flow table successively requires lower requested norm error than Original, lower realized norm error, lower rigid RMS, location within 20 mm, acceptable cuts, all reference residuals within 3 mm and complete gather commands at the target receiving lengths. Each column retains only images passing all previous columns. The last column tests an additional requirement beyond combined success. These counts describe one path through the results and cannot identify the effect of changing a command on their own.

## Training receipt

Both models completed 5,634 updates on 301,662 pairs per epoch over 18 epochs. Each epoch visited the 10,000 training examples once. The full receipt was `4d126db7e7ebbc6fe830fede4f8ec5e82c76dddd56b4634b7177f55323920806`. The mean training loss for Side changed from 0.18446 in epoch 1 to 0.18065 in epoch 18. Pair went from 0.17460 to 0.17163. The losses use different targets and cannot rank the two predictors.
