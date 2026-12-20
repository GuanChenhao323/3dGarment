# Which correct roles survive geometric matching and execution?

The [earlier Shape study](cycle-shape-results.md) checked whether one consistent cyclic correspondence could reproduce all commands. The main joint endpoint instead uses the initial geometric match and requires verification after execution. We [registered an exact replay](shape-joint-replay.md) on both 8B generators. On Geometry, Shape recovered all types and donor directions on 12 more designs than Procedure. **Both reached 71 joint successes on 500 inputs.** The 95% paired interval on the joint difference was −6 to +6 designs.

![Paired designs with an additional correct role assignment under only one reader](../paper/shape_map.svg)

## Why reuse a solve?

On a fixed drawing, incomplete correspondence or even one wrong type or donor suffices to rule out joint success. This implication does not determine T2 or post-solve fidelity. If all roles match, the deterministic Contour estimator sees exactly the drawing, pairs and roles used in the archived [fixed-reader study](fixed-reader-limit.md). We compared the entire ordered request list, including directions and numerical values, before reusing the Tight outcome. The matcher, controls and motion cap are fixed. No reference value enters the prediction.

Every stored Geometry Procedure, Program Procedure and Program Emitted joint verdict agreed with the reconstruction, including rejections. We read the existing learned Masked control on Geometry directly from the same archive. No new solver runs were used. This reconstruction cannot supply a full comparison of post-solve shape, cutting or T2 on designs that failed the role requirement.

## Results on the original assignment

Of 500 inputs, Geometry had 26 rejections and 141 complete initial matches. Program had 32 rejections and 126 complete initial matches. Each count below retains the 500 inputs. Roles counts designs with a complete match and all types and donors correct. Instructions additionally requires every numerical request to pass at 3 mm. Joint additionally requires compliance with the predicted program and independent verification, including stable rematching. The last two columns are privileged diagnostics.

| Drawing | Reader | Roles | Instructions | Joint | Joint with exact numbers | Upper bound with any numbers |
|---|---|---:|---:|---:|---:|---:|
| Geometry | Shape | 109 | 74 | 71 | 83 | 85 |
| Geometry | Procedure | 97 | 75 | 71 | 80 | 82 |
| Geometry | Graph | 98 | 71 | 68 | 74 | 76 |
| Geometry | Masked | 111 | 77 | 74 | 87 | 89 |
| Program | Shape | 94 | 70 | 67 | 76 | 77 |
| Program | Procedure | 83 | 69 | 64 | 72 | 72 |
| Program | Graph | 85 | 67 | 64 | 71 | 72 |
| Program | Emitted | 96 | 72 | 68 | 78 | 79 |

The exact-number column supplies independent values only where every predicted role is already correct. The upper bound counts role-correct designs that the reference length relaxation cannot exclude. It allows endpoints to vary independently within the existing 10 mm L1 cap, keeping the original fixed controls and circular arc pins. An unblocked design may still be impossible with shared vertices, invalid cuts or rematching. These counts apply only to unchanged initial geometry, matching and roles.

On the Geometry stream, Shape gained 23 role-perfect designs and lost 11 against Procedure. In the 23 gains, the bound excluded 13 and Contour failed numerical recovery on another five, leaving five joint successes. Among the 11 designs recovered only by Procedure, four were excluded by the bound. Six of the 11 passed the instruction test and five passed jointly. The paired difference in complete roles was +12 [1, 24]. On Program, Shape gained 19 and lost eight on roles, but gained five and lost two jointly, a difference of +3 [−2, 8]. Compared to the prior learned controls, the joint changes were −3 [−8, 1] on Geometry and −1 [−5, 2] on Program. We did not advance Shape to a full forward trial.

[All totals](../reports/shapemap_totals.csv) · [Paired differences](../reports/shapemap_pairs.csv) · [Discordant roles](../reports/shapemap_flow.csv). Intervals are exploratory paired percentiles over 10,000 design resamples with seed 1212.

## Where an amount predictor can still matter

Among the 303 designs with nonmodal gathers, 47 Geometry drawings had complete initial matches. Shape recovered all roles on 34. The reference motion bound excluded 23 of those 34. Three passed jointly with Contour. All 11 unblocked designs passed when supplied the exact numbers. For Program, 37 had complete matches, Shape recovered all roles on 25, 15 were excluded and three passed jointly. Nine succeeded with exact numbers against an upper bound of ten.

Under these conditions a perfect numerical replacement on Shape could add at most eight nonmodal joint successes on Geometry and seven on Program. The Geometry witness achieves the upper count with reference information. This leaves a limited reason to test genuinely different numerical evidence. The [internal split](arc-internal-results.md) did not support further tuning of the same pooled render features. Neither drawing stream had any complete geometric match on the 111 unseen signed contours. No scalar decision can fix that under the fixed pairing rule.

A useful next decision is where to modify the initial drawing. Separate failed stitch inventory and panel incidence from incorrect placement or shape at compatible inventories. Then compare a change in generation against the original generator with identical numerical treatment. A change to initial geometry requires new matching and scoring and cannot inherit the counts in this table.

## Reproduction

Use the [fixed-role archive](fixed-reader-limit.md) under `$out`, the [symmetric study](symmetric-execution-results.md#reproduction) and the [Shape archive](cycle-shape-results.md#reproduction) under `$star`. Run from the repository using the same private environment. Verification recomputes verdicts and compares reports to the saved tables.

```bash
twice scripts/replay_shape_map.py "$val" "$addr" "$refs" "$out" "$star"
nice -n19 "$py" -B scripts/replay_shape_map.py "$val" "$addr" "$refs" "$out" "$star" --published
"$py" -B scripts/plot_shape_map.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_internal_arcs.py
```
