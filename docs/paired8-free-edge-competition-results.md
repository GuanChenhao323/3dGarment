# S445. How much can edge assignment explain with the panel map fixed?

[Protocol](paired8-free-edge-competition.md) · [Counts](../reports/paired8_free_scores.csv) · [Changes](../reports/paired8_free_changes.csv) · [Decision](../reports/paired8_free_gate.csv) · [Figure source](../paper/plot_paired8_exclusive.py)

The initial correspondence counts reproduce [S102](free-competition-results.md). [S103](sewn-verification-results.md) previously checked the additional matches with the full grader. This analysis asks how far those outcomes are from a favorable search over **every signed map** in [S444](paired8-signed-residual-results.md). The drawings, commands and projected coordinates stay fixed throughout. All three studies use the same 500 development images.

![Fixed and variable panel assignments compared with every possible signed correspondence](../paper/paired8_exclusive.svg)

## How to read the bounds

On 48 Geometry and 56 Program drawings with a compatible sewing order but incomplete geometric correspondence, the original panel assignment admits 14 and 16 complete signed maps respectively, counting at most one success per drawing. Five and eight drawings can satisfy the reference lengths. Four and eight can satisfy every instruction as well on a single map. These are upper bounds for any edge assignment preserving that panel assignment, sewing order and orientation.

Matching only sewn edges attains both bounds. It produces 11 and 13 new stable matches. Five and eight pass the projected lengths with no cutting failure, of which four and eight also meet all commands and their own requests. The separate full checker in S103 recorded exactly those counts of gains in Verified and Joint. Requiring the matcher to preserve the reference sewing graph finds three additional initial matches per generator without any further gain on either check.

Allowing reference-guided panel reassignment increases the most favorable simultaneous count from four to 12 and from eight to 14. This still leaves 36 of 48 and 42 of 56 that cannot pass under any allowed signed map. These are bounds for the archived projections. An alternative solve could change the lengths. A different instruction list could change both tests. The data do not identify which change would repair a drawing.

## Sensitivity across all attempts

Each cell gives the number of stable, length-compliant drawings without a cutting failure and the subset also satisfying the instructions and the drawing's own requests. Stability requires identical panel and signed edge maps before and after projection. Matching uses the same panel samples throughout. Splitting changes only the edge assignment costs and inventory. All 500 attempts per arm stay in the denominator.

| Edges participating in assignment | Geometry + Procedure | Program + Emitted |
|---|---:|---:|
| Original | 78 / 65 | 76 / 64 |
| Split unsewn on generated side | 67 / 56 | 71 / 59 |
| Split unsewn on reference side | 71 / 60 | 69 / 57 |
| Split unsewn on both | 76 / 62 | 76 / 64 |
| Sewn only | 83 / 69 | 84 / 72 |
| Minimum cost preserving signed graph | 83 / 69 | 84 / 72 |

These two checks omit other T2 requirements. For example, the first row for Geometry exceeds the original Verified and Joint counts by two each. The sewn-only matcher uses reference sewing status. The last row also uses reference partners. Neither is a model input. We retain the frozen scores and study this sensitivity separately.

Of the twelve incomplete signed matches on images where only one generator verified, sewn-only recovered nine stable correspondences. Six met both checks, one Geometry and five Program. This accounts for six of the seven favorable length cases. No originally stable, length-compliant drawing without a cutting failure was lost in either arm. The registered condition passed. The six are part of the same previously studied cases, so the result cannot independently replicate S103.

## Reproduction

Use the [S444 inputs](paired8-signed-residual-results.md#reproduction) and the [four-step pilot and replay function](draft-role-graph-results.md#reproduction).

```bash
run_stage experiments.structure.paired8_free_competition "$ROOT" "$VALIDATION" "$ADDRESS" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_paired8_free_tables.py tests/test_paired8_free_limits.py
python -B paper/plot_paired8_exclusive.py
```

Protocol 0d665fd9, code ff1ebf61, aggregate validation 45333f36, figure 551b3589 and cross-check fd5814e6. Full receipt `ecdc24b8169a2e085cb376e2a8d0cd0902ff585775203567d5bc5f7e8d036402`.
