# Which gather errors put reference seams outside the motion budget?

On the [eight interventions](gather-factors.md) every initial drawing was produced successfully. All 84 original and all 84 fully corrected draws and score records reproduced exactly. We supplied the signed plan and withheld target geometry. The minimum is over signed correspondences under the original [endpoint relaxation](exact-witness-results.md). An exclusion certifies failure in that family. Zero exclusions cannot certify a valid solution.

| Target support | Reference gathers | Missed | Spurious | Reversed among shared | Initial → corrected exclusions | Site | Amount | Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Novel | 518 | 116 | 109 | 22 / 402 | 215 → 20 | 93.67 | 87.17 | 14.17 |
| Matched familiar | 481 | 85 | 97 | 6 / 396 | 204 → 22 | 75.83 | 102.33 | 3.83 |

The last three columns split the total decrease across the six orders. Site receives credit for supplying the donor when adding a missing gather. The assumed multiplier of 1.1 on insertion affects this decomposition. The difference between site and amount in the novel group is only 6.5 exclusions and their order changes across strata. For direct residual failures above 3 mm, amount leads in both groups. With all three corrections, initial cutting failures rise from 23 to 25 and 19 to 22. These results motivate testing site choice on generated plans. They do not establish an advantage of predicted rules or of applying them early.

[Presence](../reports/factor_counts.csv) · [All combinations](../reports/factor_scores.csv) · [Signed marginal reductions multiplied by six](../reports/factor_effects.csv)

Replay scripts/gather_factors.py at ed6615b2 with the ten positional inputs of scripts/witness_closure.py. Use --first then the full run, then --published to reconstruct all tables. Private completion SHA256 e423fed0b37b1c32eb010f11d59ebc2f00e613c06e805d0acf052df5c5ed00f7.
