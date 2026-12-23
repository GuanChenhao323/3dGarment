# S87. Length information and gather declarations

**Prioritize gather ratios.** On the original generated plans, 63 designs had a correct contour and directed operations but failed at least one numerical check. Supplying the true gather ratios recovered 55 of those 63. Supplying the true ease limits recovered seven. Neither intervention spoiled an existing success. One design required both substitutions under the frozen correspondence. The [registered development comparison](receiver-intervention.md) does not change any generated coordinate or the reserved test.

## Privileged inputs

We obtained a correspondence using boundary structure, types and sides after replacing all lengths and values by constants. Numerical readers then received a true receiver length or a control input. Separate interventions copied the requested values from the independent declarations. The final cyclic checker could choose any valid assignment. All incorrect directions and missing contours remained failures, so the denominator is 500 throughout.

| Intervention | Old/Old | Gains | Losses | Pair/Pair | Gains | Losses |
|---|---:|---:|---:|---:|---:|---:|
| Original | 75 | — | — | 76 | — | — |
| Training frequency | 72 | 2 | 5 | 73 | 2 | 5 |
| True receiver lookup | 79 | 5 | 1 | 80 | 5 | 1 |
| Rotated lookup | 73 | 1 | 3 | 74 | 1 | 3 |
| Exact gather ratios | 130 | 55 | 0 | 127 | 51 | 0 |
| Exact ease limits | 82 | 7 | 0 | 83 | 7 | 0 |
| Both exact | 138 | 63 | 0 | 135 | 59 | 0 |

## Decision

On Old/Old, the privileged length lookup exceeded frequency by seven designs and the rotated control by six. Against the original reader it gained four, below the five required. The descriptive 95% interval for the latter difference was 0.00 to 1.74 percentage points over 10,000 draws of 325 reference groups. Stop this lookup route. The test does not bound the value of all possible geometric features.

Giving exact gathers instead of exact ease recovered 48 more complete lists on Old/Old, a 9.60 point difference with interval 6.22 to 12.97. Pair/Pair showed a difference of 44. The plans share inputs and are not independent replications. The experiment localizes the larger numerical opportunity to gathers. It cannot show that the ratios are visible in one view. On the 42 unfamiliar graphs even the double intervention yielded only one complete program per generator. A numerical fix cannot close the structural gap.

See [counts](../reports/receiver_intervention.csv), [paired changes](../reports/receiver_intervention_pairs.csv) and [decision](../reports/receiver_intervention_gate.csv).

## Reproduction

Use the [S86 environment and archives](partial-vote-results.md#reproduction). For a fresh diagnostic run use `--first` and then no flag. To verify all evidence and public tables run

```bash
"${cpu[@]}" "$s/receiver_intervention.py" "$ft" "$star" "$paired" "$refs" --published
```
