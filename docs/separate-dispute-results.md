# Fewer excluded seams came with new cutting failures

We [kept Separate at agreements](separate-dispute.md) and used the archived angular bisector at disputes. All 500 image-conditioned plans enter every comparison. On the 304 without a dispute, the goals were identical to Separate. A further 33 matched the previous bisector exactly. Only 163 required new geometry. All 16 pilot entries reproduced when included in the full run.

| Shared gathers | Disputes | Excluded seams | Above 3 mm | Complete without exclusions | Initial cut failures |
| --- | --- | ---: | ---: | ---: | ---: |
| Typed | Typed | 466 | 1,341 | 141 | 89 |
| Typed | Bisector | 423 | 1,371 | 142 | 87 |
| Separate | Separate | 407 | 1,251 | 146 | 83 |
| Separate | Bisector | 393 | 1,329 | 147 | 86 |

All other joins use equality. The two bisector rows isolate the donor and multiplier on jointly predicted gathers. Changing their supplier to Separate removed 86 exclusions and introduced 56. The two rows with the same supplier isolate dispute handling for that supplier. The two unmodified baselines also differ on disputes, so their direct difference mixes both effects.

**Decision.** Retire this construction strategy. Compared with Separate, the crossed arm removed 52 exclusions and created 38. Thirty-two designs had fewer exclusions and 23 had more. One design escaped an initial cut failure but four acquired one. Of residuals above 3 mm, 40 were repaired and 118 introduced. Only one additional complete design in aggregate escaped all exclusions. The cutting condition in the registered gate failed. A selector based just on optimistic reachability would reward this trade. No final projection or rematching was run for this arm.

The address assignment is frozen from Free. Only 10,138 of 14,266 reference stitches are matched. Initial cut failures refer to T1 on the new drawings. The separate [timing study](typed-construction-results.md) counts failures after projection and uses fresh correspondences. Its results answer a different question.

[Counts](../reports/dispute_scores.csv) · [Paired repairs and damage](../reports/dispute_pairs.csv) · [Gate and reuse](../reports/dispute_gate.csv)

Replay scripts/separate_dispute.py at 8e7ce79f with the arguments of scripts/site_choice.py. Then use scripts/grade_separate_dispute.py at eb56bcf8 with the private root. Both use --first followed by the full run. The grading script accepts --published. Private seals are fedeed4dabd5bf37a2be6db4fb5d14caf8003cf18f303b271b90fff1129e06b0 and 85574fe1f8a75bd6152427814766e610093a6849b7ab07bba8cfb375b960d19c.
