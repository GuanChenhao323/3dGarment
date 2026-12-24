# Which equal-count misses depend on matching?

[Plan](equal-count-mapping.md) · [Breakdown](../reports/equal_mapping.csv) · [Sensitivity](../reports/equal_mapping_pairs.csv) · [Decision](../reports/equal_mapping_gate.csv)

Equal stitch counts leave 84 initially incomplete Program drawings and 79 Geometry drawings. A signed correspondence preserves panel membership, cyclic order of sewn edges, partners and orientation. It can ignore differences in free boundaries. A geometrically assigned panel can obstruct every signed correspondence even if some different panel assignment would allow one.

| First obstacle or remaining case | Program | Geometry | Program losses to G | Geometry losses to E |
|---|---:|---:|---:|---:|
| Incompatible signed sewn structures |28|31|0|0|
| Original panel assignment blocks all signed maps |40|34|0|2|
| Signed match requires higher sewn-edge cost on those panels |3|3|0|1|
| Tie at sewn-edge optimum |0|0|0|0|
| Sewn-only edge matcher finds a signed map |13|11|4|1|

The last two columns restrict to the [single-pass comparison](reader-failures-results.md) where the other baseline passed Joint. These eight cases differ from the 163 misses overall. In particular, all four Program losses admit a signed map using the original panels.

Keeping free intervals as whole piecewise curves in assignment restored complete correspondence on 12 Program and 11 Geometry drawings. Three of those four Program losses and one Geometry loss now passed Joint. The original winners remained successful. Neither side reversed a loss into an outright win. Of the 40 and 34 panel obstructions, none were recovered by changing the edge matcher.

The sensitivity analysis retained the [S191 coordinates](protect-raw-results.md), including eight changed Program drawings that had complete interval assignments and required rescoring. The [S105](interval-matching-results.md) outcomes applied unchanged to full Geometry Procedure. On all 500 designs, Verified became 84 versus 81 and Joint became 72 versus 67, with 12 gains and seven losses. The primary scores remain 76 versus 76 and 64 versus 63. This is an evaluation sensitivity involving target sewing status.

The original geometric panel assignment blocked 40/56 and 34/48 signed-compatible incomplete drawings. [Measure the cost and limits of reassignment](signed-panel-cost.md) before considering an intervention. Replay with `python -B -m experiments.structure.equal_count_mapping "$val" "$addr" "$refs" "$star" --published`.
