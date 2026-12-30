# S364. Which choices would have to change?

[Registration](scale-exchange.md) · [Exchange outcomes](../reports/scale_exchange.csv) · [Edit counts](../reports/scale_edits.csv) · [Permutation counts](../reports/scale_permutation.csv) · [Decision](../reports/scale_exchange_gate.csv)

## The direct image input

At fixed generated layout and Aligned instructions the S363 scale head has only one input left to vary, the image features. We grouped designs by identical structural picks and ordered Aligned commands. Within each group we checked equality of the address maps, variable identities and both nonvisual choices. Reassigning the **whole** vector of Joint choices from a peer is then equivalent to reassigning its image features at this head. It leaves earlier image-dependent decisions in place.

| Design subset | Designs | Groups | Variable | Feasible | Passed | Failed despite feasibility |
|---|---:|---:|---:|---:|---:|---:|
| All |500|382|358|202|124|78|
| Repeated structure and commands |165|47|78|118|86|32|
| Repeated with different Joint choices |72|24|72|44|13|31|
| No peer |335|335|280|84|38|46|

Among 694 ordered nonidentity substitutions, 14 gained a success and eleven lost one. Five different misses could become correct and six original successes could fail. Repeated substitutions of the same target are dependent. In particular the raw difference of three counts each design in proportion to the number of available peers.

We tabulated every pairing within each group. A subset dynamic program assigns image columns to design rows without replacement and counts the possible sums of successful assignments. Convolving the 382 histograms yields an exact distribution over independent uniform permutations within groups, including fixed points. It ranges from 118 to 129 passes, with mean 123.379. The original 124 has an inclusive upper tail of 0.471. Only the 72 designs in the third row can change their choices. This comparison gives little evidence of image specificity in this reader. It cannot determine what another reader could infer or explain the 46 feasible misses without peers.

## Minimum number of changes

For each candidate mapping between connected components, traverse the sewn boundary cycles and partner links from a root. Intersect the acceptable choices across every request in each bundle. Reject the mapping if a constant fails or the intersection is empty. Under each viable mapping count one change per bundle whose predicted index is outside that intersection. Minimize over mappings and then solve the minimum cost assignment of components. Checking the current choices, their union or one unrestricted instruction family uses the same computation with different allowed masks. Each bundle lies in a single component. The code verifies that condition and reproduces all seven readers' pass flags and the grid-feasible set for every design. An edit count of −1 indicates no solution under the frozen roles and menu.

Of 78 feasible misses, six needed one change, 28 needed two, three needed three, 26 needed four and fifteen needed more. Choosing one of seven intact outputs with reference assistance could rescue thirteen. Combining their choices separately at every bundle could rescue fourteen. Even this optimistic procedure leaves 64 misses. We dropped this reranking strategy.

Allowing only gather amounts to change can rescue 68. Allowing only ease can rescue nine. One requires both. No mixed bundle or overlapping recovery was found. The next [projection diagnostic](gather-menu-transfer.md) checks if the apparent opportunity survives geometric pairing and a fixed movement budget.

## Reproduction

Use the [S363 environment](acceptable-scale-sets-results.md#reproduction) including the two sealed output archives. The initial invocation verifies and groups the frozen predictions before grading the eight pilot targets. Every run uses one CPU thread.

```bash
check=("$star" "$paired" "$refs" "$data")
stages scale_exchange "${check[@]}"
run scale_exchange "${check[@]}" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_scale_exchange*.py
```

The pilot and complete receipts start 7ef8e19f and 99e4461a. Tests compare both assignment algorithms against exhaustive small cases and check the aggregate identities.
