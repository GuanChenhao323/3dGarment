# S443. What separates the two sets of 76 verified drawings?

[Protocol](paired8-exclusive.md) · [Strata](../reports/paired8_exclusive_scores.csv) · [Verification and Joint differences](../reports/paired8_exclusive_cases.csv) · [Policy paths](../reports/paired8_exclusive_paths.csv) · [Decision](../reports/paired8_exclusive_decision.csv)

The same 500 images went to two independently trained 8B adapters. Geometry generated panels and stitch addresses, then used the Procedure lookup. Program also generated its own instructions. Each verified 76 drawings. Sixty-one passed in both. We rejoined the original [fidelity](paired-fidelity-results.md), [direction](paired8-direction-results.md), command and [declaration](paired8-results.md) archives. No new drawings were generated or selected.

The 30 discordant cases were also studied in [S101](verification-paths-results.md) by changing the learned instruction source. Here the intervention on a losing drawing supplies reference declarations. Equal aggregate counts across those interventions need not refer to the same drawings.

## Initial correspondence

| Which drawing has a complete match? | Images | Geometry + Procedure verified / Joint | Program + Procedure verified / Joint | Program + Emitted verified / Joint |
|---|---:|---:|---:|---:|
| Neither | 346 | 0 / 0 | 0 / 0 | 0 / 0 |
| Geometry alone | 28 | 10 / 8 | 0 / 0 | 0 / 0 |
| Program alone | 13 | 0 / 0 | 6 / 4 | 7 / 5 |
| Both | 113 | 66 / 55 | 67 / 54 | 69 / 59 |
| All | 500 | 76 / 63 | 73 / 58 | 76 / 64 |

Of 346 designs without a complete map in either arm, T2 still passed on 26 Geometry + Procedure and 25 Program + Emitted drawings. Within the 113 matched by both, the three additional Program verifications are offset by the 10 versus seven retained when only one generator matched. These strata depend on both outputs. Conditioning on them cannot estimate the causal effect of changing the generator.

## What failed on the alternative drawing?

Each column follows the losing drawing on the 15 images verified only by the indicated winner. We order the checks by rejection, missing structural compatibility, missing geometric correspondence, then the archived solver outcome when given reference declarations. A failed diagnostic cannot establish infeasibility.

| Reason on the other drawing | Geometry alone verified | Program alone verified |
|---|---:|---:|
| Rejected generation | 0 | 0 |
| No compatible signed order | 4 | 1 |
| Compatible order, map incomplete | 6 | 6 |
| Complete, verifies with declarations | 2 | 4 |
| Complete, residual above 3 mm with declarations | 3 | 2 |
| Complete, remaining T2 failure with declarations | 0 | 2 |
| Cutting or rematching after these checks | 0 | 0 |

Across these 30 images, substituting reference declarations on the losing drawing produced six verifications. Repeating the substitution on the winning drawing retained 28 of 30. The two lost winners belonged to Program. Of the 15 Program-only verifications, 11 already passed with Procedure on the same Program geometry. Of the 15 Geometry-only verifications, two also passed when Procedure was applied on Program geometry, then failed when the emitted instructions were used. One additional image passed at both endpoints but failed at the intermediate Program + Procedure step.

The winning policy preserved or improved both IoU and stitch F1 versus the losing policy on 10 of 15 Program wins and nine of 15 Geometry wins. With the three-condition Joint criterion the intersection fell to 53, with eleven unique to Program and ten unique to Geometry. Thirteen of these 21 Joint differences lacked a complete initial map on the other drawing. Both numerators include failures and do not reuse the verification groups as Joint groups.

Seventeen missing maps exceeded the registered threshold of fifteen. Twelve admitted a signed structural correspondence. We [test the actual projected lengths](paired8-signed-residual.md) to separate missing maps from independent instruction and length failures.

## Reproduction

Use the private [8B validation archives](paired8-results.md) and [direction audit](paired8-direction-results.md#replay). CONT is the sealed continuation scoring directory containing all.json. Use the [pilot and replay function](draft-role-graph-results.md#reproduction) with one CPU thread.

```bash
run_stage experiments.structure.paired8_exclusive "$ROOT" "$VALIDATION" "$ADDRESS" "$CONT"
python -B -m pytest -q -p no:cacheprovider tests/test_paired8_exclusive_tables.py
```

Protocol 857e3ffb, code 378612e7, aggregate checks b9e44562. Full receipt `a16773d80d79f3ca6d9e14fc0f4afc31e7ed6a5a3361fcafa031100afd0a69b1`.
