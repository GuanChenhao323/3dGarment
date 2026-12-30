# S377. Exposure is concentrated on the panels that changed

[Design](chord-context.md) · [Paired errors](../reports/chord_location.csv) · [Decision](../reports/chord_context_gate.csv)

We compared the frozen coordinate head on the 139 training design pairs from [S375](exposed-chord-training.md). Each had the same signed sewing order and a unique match for all sewn edges, with transported training declarations. A gap is the number of free edges between consecutive sewn edges, including wraparound. At least one gap differed on each of 204 panels. Another 1,043 had identical cyclic gap counts under the unique map. A different gap count can mean that a free stretch was inserted or removed entirely. We therefore avoid interpreting all 204 changes as subdivision of an existing stretch.

| Generated panel | Panels | Ports | Annotated context (mm) | Predicted context (mm) | Mean paired change (mm) |
|---|---:|---:|---:|---:|---:|
| Unchanged before first change |343|2,225|27.980|28.451|+0.471|
| First changed |139|1,324|31.186|36.631|+5.445|
| Unchanged after first change |700|3,480|34.094|34.027|−0.068|
| Subsequent changed |65|415|31.186|45.321|+14.135|
| All |1,247|7,444|31.587|33.453|+1.866|

We summed the change in chord distance on each panel, then summed the positive panel totals. Changed panels account for 16,496.106 of 21,678.371 mm (76.1%) of that increase. Their signed mean difference was +7.519 mm per port. Changed panels got worse in aggregate in 76 of 139 garments. Unchanged panels averaged +0.143 mm. Values are rounded after differencing. The first changed panel had median position two and was the first panel on 56 designs.

The result passes the local criterion. Later panels with unchanged gaps show no average degradation. These observations do not isolate the local cause, since partners, ordering and other gaps can change together. We next test whether correcting the presence of a free run and correcting its internal subdivision have distinct effects. These are in-sample plans using the true commands on both sides. The experiment does not measure sewing success.

## Reproduction

Use the S375 training paths and S356 shell helpers. Individual panel traces remain private. The fit archive is checked before measuring the unadapted model. The first run produced receipt ecdd38d5.

```bash
fit=("$ft" "$data" "$serial" "$plain" "$relations" "$vectors/full" "$star")
run chord_context "${fit[@]}" "$(receipt exposed_chord_fit)"
run chord_context "${fit[@]}" "$(receipt exposed_chord_fit)" --published
python -B -m pytest -p no:cacheprovider -q tests/test_chord_context*.py
```
