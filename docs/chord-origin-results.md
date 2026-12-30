# S379. Does the first vertex account for the remaining error?

[Protocol](chord-origin.md) · [Predictions](../reports/origin_chords.csv) · [Decision](../reports/origin_chord_gate.csv) · [Count intervention](free-gap-intervention-results.md)

![Reindexing an illustrative panel and the distances from each training context to the same target chords.](../paper/cyclic_origin.svg)

We start the generated panel at the reference's first sewn port, preceded by as many of its leading free edges as the generated run permits. We reinsert every seam in the list of open pointers in the new order. Each opening records which of the two operands came first and whether to flip the join. Each closure points back through the live list. Decoding must recover the directed seam addresses exactly. A cyclic shift changes only numbering, with no rigid motion of the pattern.

After the count intervention, shifting the remaining 61 panels recovered all 139 annotated action sequences and every original annotated-context chord error. With generated counts, shifting 63 panels helped 21 designs and harmed 21. The model failed the registered screen for a standalone change of origin.

| Boundary supplied to the same head | Edge mean (mm) | Garment mean (mm) | Improved / worse vs generated |
|---|---:|---:|---:|
| Generated |33.453|37.776|0 / 0|
| Target counts |33.399|37.274|62 / 77|
| Target origins |33.974|37.874|21 / 21|
| Target counts and origins |31.587|32.003|79 / 60|
| Annotated |31.587|32.003|79 / 60|

The effect depends on order. Changing the origin alone worsened the mean by about 0.52 mm, but changing it after correcting counts improved the mean by about 1.81 mm. Averaging the two orders attributes reductions of 1.220 mm to counts and 0.645 mm to origins. The origin chosen when a leading free run is short can itself depend on the available count. The averages cannot be interpreted as independent effects.

The paired actions were selected for discrepancies in the training split. Every row uses transported training instructions. We learned that the frozen predictor is sensitive to an equivalent numbering of a corrected contour. We have no evidence here that a generator can choose the preferred numbering from an image.

## Reproduction

Use the S375 training paths, S356 shell helpers and the [S378 archive](free-gap-intervention-results.md#reproduction). Replaying the unshifted inputs must recover the previous per-design distances exactly. The S379 receipt begins 4e79ec56.

```bash
fit=("$ft" "$data" "$serial" "$plain" "$relations" "$vectors/full" "$star")
run chord_origin "${fit[@]}" "$(receipt exposed_chord_fit)"
run chord_origin "${fit[@]}" "$(receipt exposed_chord_fit)" --published
python -B scripts/plot_cyclic_origin.py --check
python -B -m pytest -p no:cacheprovider -q tests/test_chord_origin.py tests/test_origin_chord_tables.py
```
