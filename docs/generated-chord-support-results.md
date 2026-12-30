# S374. When can a generated boundary be paired with training coordinates?

[Design](generated-chord-support.md) · [Counts](../reports/chord_support.csv) · [Decision](../reports/chord_choice.csv) · [Code](../experiments/structure/generated_chord_support.py)

[The preceding comparison](panel-rotation-transfer-results.md) suggested that free boundary subdivisions matter even when the predicted signed sewing order is correct. [SewFusion](https://arxiv.org/html/2609.23548v1) exposes its panel geometry generator to generated topology during training. The supervised object we examine here is a directed chord on a specific sewn edge. Without panel names, changing the subdivision may change the integer addresses of those chords.

We decoded the frozen Joint model on its first 1,024 training images using cached input features. We kept the training normalization, checked the first 128 feature vectors against the original loader, and decoded in blocks of 128. Training action sequences were compared only after prediction. These are in-sample plans. The data are unsuitable for estimating performance on new images.

For every pair of connected components we enumerated all matches preserving the ordered sewn edges and stitch flips. We deleted the row and column of each candidate component pair and required a perfect matching on the remainder. This eliminates locally plausible assignments that cannot extend to a complete garment. On the surviving component pairs, a generated sewn edge has a unique address exactly when all mappings agree on the same target panel and edge. A panel qualifies when it has sewn edges and all of them have unique targets. A whole design requires this on every panel. This deliberately ignores the information in panel names and unsewn boundaries when resolving symmetry, even in the exact group.

| Generated structure | Count | Same action sequence | Sewn edges | Unique edges | Panels with every sewn edge unique | Entire design unique |
|---|---:|---:|---:|---:|---:|---:|
| Complete boundary |789|753|48,128|45,590|7,851 / 8,692|642|
| Only sewn order |179|0|8,794|8,306|1,388 / 1,556|139|
| No signed order |56|0|5,092|0|0 / 886|0|
| All |1,024|753|62,014|53,896|9,239 / 11,134|781|

All images returned a plan. For the 179 cases most relevant to changing subdivision, 139 had a unique match for every sewn edge and no isolated panel. We selected these 139 for [paired training](exposed-chord-training.md). They supply 7,444 target chords. A unique map does not imply the generated contour is feasible or that the image uniquely determines the commands.

## Reproduction

Reuse the [boundary energy training artifacts and visual inputs](boundary-energy-results.md) and the S356 shell helpers. Store all action sequences, case ranks and target addresses on the server outside version control.

```bash
args=("$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features")
stages generated_chord_support "${args[@]}"
run generated_chord_support "${args[@]}" --full --published
python -B -m pytest -q -p no:cacheprovider tests/test_generated_chord_support.py tests/test_chord_tables.py
```

Receipts start d4efc3bc for the pilot and 0158ca93 for all 1,024. A second decoding reproduced the action lists, maps and tables. Tests enumerate all 512 binary three-by-three assignment matrices and check a component swap and an unambiguous change of subdivision.
