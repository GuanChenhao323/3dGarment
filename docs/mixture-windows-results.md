# S294–295. Better role counts do not guarantee better sewing instructions

[Decision protocol](mixture-windows.md) · [Signed counts](../reports/window_programs.csv) · [Paired changes](../reports/mixture_window_pairs.csv) · [Decision](../reports/window_gate.csv) · [Numerical audit](mixture-support.md) · [Partition](../reports/mixture_support.csv) · [Transitions](../reports/mixture_transitions.csv)

With the same network weights and generated Height layouts, choosing values by estimated agreement improves the number of designs with every operation and side correct from 208 to 213. Yet full programs fall from **122 to 117**. Four newly pass and nine cease passing, a change of −1.00 percentage point (95% paired interval −2.29 to +0.22). We keep the original comparator. The complete-program counts concern signed correspondence before geometric assignment or execution.

![Paired effects and numerical support](../paper/mixture_recovery.svg)

## Tests on generated layouts

| Height, 500 prompts | Operation types | With donors | With amounts | Minimum edits with amounts |
|---|---:|---:|---:|---:|
| Original Height | 211 | 201 | 119 | 1,346 |
| Independent | 223 | 212 | 118 | 1,264 |
| Constant, Independent at 150 mm | 223 | 211 | 101 | 1,309 |
| Separate, Independent on Free | 224 | 212 | 111 | 1,262 |
| Shared | 221 | 208 | 122 | 1,305 |
| Numbers, same roles as Shared | 221 | 208 | 117 | 1,278 |
| Fixed, Shared at 150 mm | 222 | 210 | 109 | 1,338 |
| Local, Shared on Free | 225 | 213 | 117 | 1,264 |

Edits are minima over signed correspondences on the 323 compatible layouts. Local gains 14 and loses six against Fixed. It reduces the required full edits by 41 relative to Shared while losing five entire programs. The numerical control Numbers and Local reach the same total, with two gains and two losses between them. The estimated receiver length improves decisions over a constant length, but neither comparison justifies replacing the original atom decoder.

| Generated layouts | Shared → Local, all 500 | Local on unfamiliar contours, 111 | Local on unfamiliar graphs, 42 |
|---|---:|---:|---:|
| Height | 122 → 117 | 4 | 0 |
| Repeat | 121 → 115 | 4 | 0 |
| Address | 121 → 118 | 5 | 1 |
| Incident | 124 → 120 | 4 | 0 |

No new full program appears relative to the original planners on the novel graph subset. The preregistered drawing criterion fails. None of these instruction comparisons provides evidence for improved simulation.

## Computing an agreement probability

Keep the four-component command predictors from [S293](shared-program-mixture-results.md). A candidate must agree with the operation and donor. For each numerical atom r, set s to 1 for ease and 0 for gather. Given an estimated receiver length L, all predictions between r − 3(s + r)/L and r + 3(s + r)/L pass the numerical check against that atom. Use the admissible domain of the requested operation. Equality has its own atom.

Within each direction and type, every maximal collection of overlapping intervals contains the smallest upper endpoint among its members. Enumerate those endpoints, sum the probability of every atom covering each endpoint, then choose the highest mass. Project the weighted median of the covered values into their common interval. On exact ties keep the first candidate. For a single seam this maximizes expected agreement under the finite model distribution at fixed L. For Shared choose among five whole lists by combining the component-wise products of the covered probabilities. This last step is approximate. The independent checker still uses the reference receiver lengths and original continuous amounts.

- **Local** uses the receiver edge from the planner’s unprojected Free drawing. A donor reversal therefore changes which edge supplies L.
- **Fixed** replaces every length by 150 mm. It decodes the same Shared weights.
- **Numbers** fixes Shared's original operation and donor, then uses the marginal interval decision at the Free length.
- **Separate** and **Constant** apply local and fixed decisions to the Independent fit.

The reference never enters either decoder. Each stage replays the original atom choice. Scoring verifies equality of the saved maps and failed addresses for Original, Independent and Shared before comparing decisions. The comparison concerns intentional commands. It cannot establish a change to cutting, rematching, execution or draping.

## Which errors could more numerical precision address?

For a fixed signed role match every reference seam must be visited exactly once. Each directed amount in the 107-command vocabulary is available on either side. Therefore an evaluator may fill in all amounts successfully if and only if every reference receiver admits at least one compatible value. A different correspondence cannot erase an unrepresentable reference amount. The [audit](../experiments/structure/mixture_support.py) replays the stored role match, projects each target to its nearest atom of the correct type and checks the same 3 mm test. This uses independent target data only for diagnosis.

| Height, mutually exclusive outcomes | Shared | Independent |
|---|---:|---:|
| No signed sewing match | 177 | 177 |
| Signed but no complete type and donor match | 115 | 111 |
| Roles correct, some amounts unavailable | 38 | 41 |
| Roles correct, suitable amounts available but missed | 48 | 53 |
| Complete program | 122 | 118 |

The Shared model has 86 designs with recoverable roles and an incomplete program. The discrete vocabulary excludes 38 of them (44.2%), involving 68 gather sites and no ease sites. At fixed roles, reference-guided selection could reach 170 full programs with this vocabulary or 208 with unrestricted numbers. Those figures are ceilings. They do not imply that the amounts can be inferred from a render. For the 42 novel graphs the Height plan has only one complete role match and it is missing suitable values on four gathers.

Of the nine Shared successes lost by Local, two lose the role match and seven retain it but fail the amount check. Of the four gains, one recovers a role match and three correct numbers. None requires a value unavailable in the grid. The [registered decision](../reports/mixture_resolution_gate.csv) favors improving the predictor over refining the grid alone. A useful next comparison would learn the numerical distribution from continuous targets, keeping generated addresses and the role choice fixed. The open question is whether the render supports these decisions. A predictive improvement must still be checked for independent drawing quality.

## Reproduction

Use [the S293 archives and environment](shared-program-mixture-results.md#reproduction) with the original S287 drawings. Revision ebfa4e2b separates the output directory and paired CSV from the unrelated spatial window study. The earlier name conflicted with its protocol. The guard stopped the write before evaluation. The corrected scorer uses the same sealed predictions.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_command_windows.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixture_windows "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixture_windows "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_mixture_windows "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
sha256sum "$star/window_predictions"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_mixture_windows "$star" "$paired" "$refs" "$(sha256sum "$star/window_predictions/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_mixture_windows "$star" "$paired" "$refs" "$(sha256sum "$star/window_predictions/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_mixture_windows "$star" "$paired" "$refs" "$(sha256sum "$star/window_predictions/all/done.json" |cut -d" " -f1)" --full
sha256sum "$star/mixture_window_grade"/{first,all}/done.json
```

For the conditional numerical audit use revision b16cb3e2. It also contains the two previous stages. Keep raw witnesses on the research server. Rebuild the figure from aggregates with `python -B -m experiments.structure.plot_mixture_recovery` at revision 17627ffc or later.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.mixture_support "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.mixture_support "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.mixture_support "$star" "$paired" "$refs" --full
sha256sum "$star/mixture_support"/{first,all}/done.json
```

| Archive | Pilot SHA-256 | Full SHA-256 |
|---|---|---|
| S294 predictions | `d7b0884276e002b378e16ddef2ce23669b7f7ab07b8d5617bfd916bc09c2e70c` | `e93975f6d65ef8048b7891f7a9cbc3f15c71ae76766de499135a8ea2f24cf3c6` |
| S294 scores | `4a21e70813a3a1abc422125bf1551fde1e4da585b3a579eb1b0dbe5eb3754a00` | `d7327b8f09defa30b8af58db9fc442d7ab7cbc719442945dc373ff795a05657b` |
| S295 trace | `5f43e71bafad9071d4fda4fd724f5482c34e696e77cb68ec05778a5950a68734` | `29dca7f94cec3e9e6fdac97b90d2d3e1efbc97cf5412e8df38d561cbc010877a` |
