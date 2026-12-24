# The effect of predicting the instruction depends on the drawing

[Protocol](reader-coverage.md) · [Outcomes](../reports/reader_totals.csv) · [Paired intervals](../reports/reader_contrasts.csv) · [Contributions](../reports/reader_strata.csv) · [Decision](../reports/reader_priority.csv)

## One image pass per model

Each adapter was trained on the same 10,000 designs. E generates the drawing and instructions. Protected E additionally uses a training lookup to screen changes. G generates its own Geometry drawing and uses the same lookup as its source of instructions. Its full projection does not need another adapter. Both have the same per-vertex movement budget. E with protection spends extra CPU work on selection.

| Method | T2 | Strict | Verified | Joint | Mean IoU | Mean pair F1 |
|---|---:|---:|---:|---:|---:|---:|
| Geometry equal |102|68|65|34|.678495|.626414|
| Geometry G full |109|81|76|63|.680168|.626655|
| Program E full |108|78|76|64|.671157|.610480|
| Program E protected |110|78|76|64|.672273|.614135|

Against full G, protected E gained 21 T2 passes and lost 20. Strict gained 13 and lost 16. Verified had 15 gains and 15 losses. Joint gained 11 and lost ten. The Joint difference was +.2 percentage points [−1.6, 2.0] with paired image resampling and [−1.76, 2.28] with sewn-order resampling. IoU and F1 point estimates fell by .007895 and .012520 respectively. Against equality, Joint rose by 30 designs. The stronger lookup comparison does not establish a whole-drawing advantage.

## Where the Joint difference arises

This partition uses target assignments for explanation after grading. Neither generator sees the group.

| Complete initial correspondence | Images | E Verified | G Verified | E Joint | G Joint | Joint gains | Joint losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neither |346|0|0|0|0|0|0|
| Program only |13|7|0|5|0|5|0|
| Geometry only |28|0|10|0|8|0|8|
| Both |113|69|66|59|55|6|2|
| All |500|76|76|64|63|11|10|

When both assignments were complete, E gained four net Joint passes. Asymmetric coverage cost three. Eight of the ten losses occurred on incomplete Program drawings. No choice of instructions on fixed initial assignments can turn those eight into Joint passes. Of the 110 T2 passes with protected E, 32 lacked complete correspondence.

## Fixed drawings and reader exchange

With the [same protection](protection-transfer-results.md) in each cell, changing Procedure to Emitted on Program improves Joint from 58 to 64. On Geometry, changing Procedure to Continued improves it from 63 to 69. The paired interaction is zero with five positive and five negative images. Under either reader, moving from Geometry to Program costs five net Joint passes. The two pathways both give +6 − 5 = +1. Protected Geometry uses an additional image pass even when its continuation only advises the lookup. Drawing changes also change the second reader, so the decomposition is accounting, without a causal interpretation.

Ten designs verified under G were incomplete under E, compared with seven in reverse. E verified 12 drawings that missed Joint. The registered count condition for prioritizing coverage alone was not met. [Separate the remaining failure sets](reader-failures.md) before deciding where to intervene.

Replay with `python -B -m experiments.structure.reader_coverage "$addr" "$star" --published` after verifying both protected archives.
