# Correcting amounts accounts for 13 of 23 additional passes when gathers are distinguishable

[Protocol](amount-stratum.md) · [Replay](../experiments/structure/amount_stratum.py) · [All strata](../reports/amount_stratum.csv)

Of the 296 images with at least one gather distinguishable from 1.10, 143 had a compatible order and 70 already predicted every gather site and donor correctly. Only those 70 received the measured intervention. Keep every original instruction address and the predicted two-length norm, then use the reference multiplier on each predicted gather. This is a reference-assisted diagnostic. No model can use the test for membership at inference.

| Check on the same 296 images | Original | Correct amounts on 70 | Supply directions on all 143 |
|---|---:|---:|---:|
| Cut |122|122|122|
| Length |2|59|106|
| Position |22|24|30|
| Combined |1|14|24|

Correcting amounts gained 13 combined passes and lost none. Twelve of the gains already met 20 mm on the initial closure. The change of 4.39 percentage points has a paired 95% interval of 2.36 to 6.76 by image and 1.12 to 7.78 by signed order. Supplying directions on the remaining compatible designs added ten passes and lost none. That second change mixes site, donor and amount corrections. It cannot quantify the effect of site prediction alone. The unchanged cut total for the second change hides one gain and one loss.

Across all 500 images, the three combined counts were 60, 73 and 85. The same 13 gains account for the entire change at the first step. None of the 111 unfamiliar contours or 42 new graphs gained at that step. Only seven unfamiliar contours and zero new graphs met the initial site and donor condition. Numerical accuracy cannot address missing topologies.

## Decision and replay

Thirteen exceeds half the net change of 23 in the registered population. Before adjusting the planner, test how much information an image supplies about the amount beyond what the predicted graph and local geometry already imply. Keep retrieval and fixed-value controls. The 13 successes are an explanatory subset selected by the intervention. Using those cases alone to fit or select a predictor would invalidate a comparison.

Code f417f602 checks the S210 receipt `a49f29b2619239f712c65a3c4a8eb7c0c034a9deb20fee12c7512f7e6fe9ad64`, original ordered stitch lists, predicted roles, supplied ratios and individual pair norms. It reads the source hashes for all 500 designs and reuses the sealed constructions. No prompts, drawings or splits change. `amount` in the table compares the restricted intervention against Original. `remaining` compares Direction against that intervention. The column `already_located` counts gains that met the location test under Original. Interval columns are in millionths of the row denominator. Use the [server variables](sewn-spacing-replay.md).

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_amount_stratum.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.amount_stratum "$star" "$paired" "$refs" | diff -u reports/amount_stratum.csv -
python -B -m pytest -q -p no:cacheprovider tests/test_seam_size_reports.py
```
