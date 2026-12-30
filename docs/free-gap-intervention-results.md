# S378. Correcting free-edge counts leaves most of the exposure gap

[Registration](free-gap-intervention.md) · [Interventions](../reports/gap_edit.csv) · [Decision](../reports/gap_edit_gate.csv) · [Local comparison](chord-context-results.md)

We retained the generated panel order and every opening, closing and orientation token. After each sewn edge we counted free edges up to the next sewn edge on the same cyclic boundary. A change from zero to a positive number or back alters whether the two seams touch. Two different positive counts change the subdivision of a free run. For a gap crossing the start of the panel we retained the number of leading free edges up to the new total and put the remainder at the end.

Of 204 locally changed panels, 202 had only positive-count changes on 138 garments. The other two panels changed presence on one garment. No panel had both. The experiment intervenes on the input to the coordinate head. Each edited stream retained the transported reference commands and the original paired order for scoring. All 139 designs and 7,444 sewn ports entered every mean. No panel or sequence required fallback.

| Gap information supplied | Designs edited | Mean distance (mm) | Improved / worse designs vs generated |
|---|---:|---:|---:|
| None |0|33.453|0 / 0|
| Presence changes only |1|33.391|1 / 0|
| Positive counts only |138|33.461|61 / 77|
| Both |139|33.399|62 / 77|
| Full annotated sequence for comparison |139|31.587|79 / 60|

Averaging marginal reductions over the two intervention orders gives +0.063 mm for presence and −0.008 mm for positive counts. The one presence case cannot establish an effect across designs. With both supplied, 1.811 of the original 1.866 mm mean gap remained. All differences were computed before rounding. We stop the proposed gap-count branch.

## Why does any discrepancy remain?

An [independent address check](../experiments/structure/verify_free_gap_intervention.py) established that every corrected panel had its target edge count and every sewn address mapped by one cyclic offset per panel. The stitch pairs and their flip flags were preserved. On 99 designs (5,802 ports) the action sequence exactly matched the annotated one. The per-design error also matched exactly. On the remaining 40 designs (1,642 ports), 61 panels had different starting indices. No panel changed its position in the sequence. These 40 designs accounted for the entire remaining signed difference of 13,483.159 mm. We test numbering while retaining the original counts [separately](chord-origin.md).

## Reproduction

Use the same training folders and S356 command helpers as [S377](chord-context-results.md). The per-design intervention trace stays on the server. The first run produced receipt 7d5d19b9.

```bash
fit=("$ft" "$data" "$serial" "$plain" "$relations" "$vectors/full" "$star")
run free_gap_intervention "${fit[@]}" "$(receipt exposed_chord_fit)"
run free_gap_intervention "${fit[@]}" "$(receipt exposed_chord_fit)" --published
run verify_free_gap_intervention "$star" "$data" "$(receipt free_gap_intervention)"
python -B -m pytest -p no:cacheprovider -q tests/test_free_gap_intervention.py tests/test_gap_edit_tables.py
```
