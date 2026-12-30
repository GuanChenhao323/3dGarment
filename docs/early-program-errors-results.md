# S328. Correct roles still leave 54 incorrect numerical programs

[Plan](early-program-errors.md) · [First error by generated structure](../reports/early_program_stages.csv) · [Reference roles and alternate commands](../reports/early_program_roles.csv)

We replayed the 500 [AA development results](count-conditioned-drawings-results.md) with the original initial correspondences, independently harvested declarations and receiver lengths. This diagnostic never selects instructions during generation. The first error per design is exclusive. A complete program must recover every command at its transferred address within the original 3 mm test.

| First obstacle or success | All 500 | Unfamiliar contour 111 | Unfamiliar graph 42 |
|---|---:|---:|---:|
| Incorrect stitch total | 160 | 70 | 34 |
| Same total, incompatible graph | 9 | 3 | 0 |
| Other incomplete transfer | 138 | 28 | 7 |
| Wrong totals of operation types | 31 | 3 | 1 |
| Correct totals, wrong locations | 1 | 0 | 0 |
| Correct types, wrong donor | 8 | 1 | 0 |
| Correct types and sides, wrong values | 54 | 2 | 0 |
| Correct program | 99 | 5 | 0 |

Of 307 incomplete transfers, 169 were impossible under a bijection preserving the participating multigraph. Among the other 138, five differed in signed order, 65 agreed on sewn order but had different free boundaries and 68 even matched the discrete contour. These categories describe generated connectivity on the same actions used in S323. They do not establish that a particular panel association was correct.

Among 193 complete matches, 94 programs were incorrect. Neither the original Height vector nor the training mode vector recovered any of these 94 in full at the fixed AA addresses. Among the 54 numerical failures there were 236 incorrect gather requests on 43 designs and 26 incorrect ease requests on 11. A continuous amount predictor can address this failure class, but its direct scope on the 42 unfamiliar graphs here is zero. We pursue two distinct checks. [S329](boundary-to-geometry.md) tests the transfer of a different layout planner to coordinates. An amount experiment needs to change only the predicted numbers and measure whether an accurate number survives geometric execution.

## Reproduction

Use the [S324 environment and archives](count-conditioned-drawings-results.md#reproduction) and [S323 signed structure records](height-target-order-results.md#reproduction). Run the pilot as written, repeat with `--published`, expand with `--full`, and replay the full analysis with `--full --published`.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.early_program_errors "$star" "$paired" "$refs"
```

Code c6d36145, pilot 3b477af4, full efa398d65a74511aced697ada2fd879123e3881198322ea9ebd46eff6b56ee07.
