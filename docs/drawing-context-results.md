# Identical drawing actions still leave 49 incomplete matches

In the [Program-guided experiment](single-draft-results.md), 17 designs gained the correct graph and 13 of those still lacked a complete match. On **seven of these 13** the frozen drawing network already received the exact reference action sequence for that image. Replacing predicted actions by teacher actions would leave its input unchanged. This passes the [decision rule](drawing-context-identity.md) for testing another source of geometry.

We reconstructed the target both from its signed stitch graph and from training supervision. We also serialized the actual selected named plan and required exact agreement with the archived anonymous actions. Checks ran first on ranks 1–8 and 113–120 and then on all 500 development designs. No drawing was retrained or selected using these labels.

| First difference under Program guidance | Designs | Complete | Verified | Joint success |
| --- | ---: | ---: | ---: | ---: |
| Panel connections or multiplicity | 170 | 0 | 0 | 0 |
| Signed sewing order | 15 | 7 | 4 | 2 |
| Free boundary subdivisions | 120 | 53 | 31 | 9 |
| Serialization of an equivalent signed contour | 55 | 32 | 13 | 4 |
| Operand order only | 0 | 0 | 0 | 0 |
| No action difference | 140 | 91 | 66 | 43 |

A correct signed contour in 195 designs gave identical actions in only 140. Of those, 137 had the same set of panel names. Of their 1,093 panels, 1,071 also agreed on every local address, partner, flip and operand. Among the remaining 360 images with different actions, 1,390 of 3,904 predicted panels retained an exact local context. The unguided Joint planner supplied identical actions on 132 images, with 92 complete matches. These are different subsets, so their conditional success rates do not measure a treatment effect.

Nine of the 17 newly correct graphs had identical actions. Only two of those nine matched completely. The identity check rules out an action substitution as a repair on the other seven. It cannot distinguish ambiguous images, incorrect dimensions, curve errors or a failure of the independent assignment. We next [test centered panel geometry](panel-chord-transfer.md) while holding the generated plan fixed.

[Verification code](../scripts/drawing_context_identity.py) · [All strata](../reports/drawing_context_stages.csv) · [Decision](../reports/drawing_context_gate.csv)
