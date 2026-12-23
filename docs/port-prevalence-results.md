# Removing training prevalence cannot restore the unfamiliar graphs

[Protocol](port-prevalence.md) · [Selections](../reports/port_prevalence.csv) · [Bounds](../reports/port_prevalence_bound.csv) · [Decision](../reports/port_prevalence_gate.csv) · [Independent check](../reports/port_prevalence_check.csv)

We scored each S74 assembly by its mean neighborhood similarity to all 10,000 training garments. This measures how common its panel neighborhoods are in aggregate. Subtracting this quantity from the predicted score removes the preference that would be obtained by giving every training example the same weight. Shift uses a different image to score the same list and subtracts the same mean. Only the score changes. Each policy returns one proposal before seeing the target.

| Policy | Graph / 500 | Contour / 500 | Graph / 111 unfamiliar contours | Graph / 42 unfamiliar graphs |
|---|---:|---:|---:|---:|
| S73 option scores | 317 | 185 | 26 | 4 |
| S74 neighborhood scores | 303 | 175 | 23 | 0 |
| Training mean alone | 118 | 75 | 1 | 0 |
| Neighborhood minus mean | 306 | 176 | 24 | 2 |
| Shift minus mean | 73 | 47 | 5 | 0 |

On all 500, subtracting the mean changed 56 graph choices and gained 13 hits while losing ten against S74. It gained 25 and lost 36 against S73. On the 42 unfamiliar graphs, three correct graphs moved ahead of their S74 winner. Two won and one still lost to another alternative. Neither of the two selected graphs had the exact cyclic contour. Across this subset the residual lost three and gained one against S73. These results reject the use of the residual for subsequent generation.

## What could another coefficient achieve?

For a reachable target t, its S74 score y and mean similarity p, a subtraction coefficient α in [0,1] must satisfy the following for every rival j.

$$
\alpha (p_t-p_j) \le y_t-y_j .
$$

The scores use the same integer billionths as the selector. Intersect all half intervals exactly with rational arithmetic. Ties count as possible. We allow a separate coefficient per design with access to the correct graph. This gives an optimistic upper bound for every fixed coefficient and every image-dependent scalar rule in this range. It does not apply to other output kernels or to S73, which uses a different score. The [independent implementation](../experiments/structure/check_neighborhood.py) tests each endpoint and line crossing with a separate multigraph representation.

| Inputs | Missing from list | One rival always ahead | Multiple rivals needed to exclude target | Can reach the top |
|---|---:|---:|---:|---:|
| 500 overall | 72 | 111 | 0 | 317 |
| 111 unfamiliar contours | 46 | 35 | 0 | 30 |
| 42 unfamiliar graphs | 26 | 14 | 0 | 2 |

For every reachable but excluded target, a single alternative had a strictly higher score at both endpoints. Its advantage is linear in the coefficient and remains positive between them. The 317 upper bound is numerically equal to the number selected by S73, with no implication that the same designs are recovered.

Even with this privilege, at most **two of 42** unfamiliar graph targets can be recovered. Of 16 reachable targets, 14 cannot attain a top score at any allowed coefficient. We stop this family of scalar corrections. The failure concerns graph scoring on these candidate sets. It cannot establish that an image lacks useful evidence or that executable sewing rules fail once the intended graph has been found.

## Reproduction

Begin with the [S74 receipts](port-neighborhood-results.md#reproduction). For fresh predictions run with `--first`, then without a flag. Repeat that sequence for grading only after sealing predictions. The last line verifies four full archives and independently evaluates every score interval.

```bash
"${cpu[@]}" "$s/port_prevalence.py" "$ft" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_port_prevalence.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/check_neighborhood.py" "$ft" "$star" "$paired" "$refs" --published
```
