# Different drawings account for eight of the ten lost Joint successes

[Protocol](reader-failures.md) · [Breakdown](../reports/reader_failures.csv) · [Decision](../reports/reader_missing.csv)

We compare the single-image methods in [S194](reader-coverage-results.md). E uses the protected emitted program. G uses the Geometry drawing with full Procedure projection. Each failure appears in one row, with rejection and initial matching checked first. Lost means the other method passed Joint on that image.

| First failure | All E failures | E lost to G | All G failures | G lost to E |
|---|---:|---:|---:|---:|
| Rejected |32|0|26|0|
| Too few stitches |180|2|171|1|
| Too many stitches |78|2|83|0|
| Equal count, incomplete assignment |84|4|79|4|
| Complete but unverified |50|2|65|3|
| Verified, incomplete instruction recovery |12|0|13|3|
| Verified and recovered, own requests fail |0|0|0|0|
| Total |436|10|437|11|

**Two disjoint problems.** Of the 374 Program outputs without complete assignments, 258 have the wrong stitch count. Among the eight incomplete losses to G, four have the right count. None of the four structural categories has a strict majority in both populations. Increasing stitch counts indiscriminately would also move the 78 overpredictions in the wrong direction. Continue the already registered [count-diverse search](count-frontier.md) as a list-coverage test with its own generator. Keep equal-count assignment failures separate.

**Limits of switching readers.** Twelve E drawings verified but missed Joint. All had incorrect instructions. Neither switching to Procedure on the same drawing nor choosing either protected reader on the other drawing recovered any of the twelve. Across all 436 E failures, Procedure on the same drawing added zero Joint successes. Even an evaluator allowed to choose the better of these two complete outcomes per image would stay at 64. This bound does not apply to recombining individual instructions or changing the drawing.

On Geometry, Continued recovered five of the 13 verified rule failures and two additional complete but unverified designs. It also lost one existing success. Keeping either success by reference would yield 70 Joint passes. Continued incurs a second image pass, and the reference choice is diagnostic. The `alternate` column counts successes with the other protected reader on the same drawing. The `other` column counts the union of protected successes on the other drawing.

Reproduce with `python -B -m experiments.structure.reader_failures "$addr" "$star" --published` using the archived S194 outputs.
