# S508. Fixed panel widths and the capacity of a pooled edge list

[Protocol and source links](packed-seam-queries.md) · [Counts and maximum lengths](../reports/packed_query_capacity.csv) · [Decoder](../experiments/structure/packed_seam_queries.py) · [Audit](../experiments/structure/audit_packed_queries.py)

## Result

The three fixed limits together exclude every one of the 42 unfamiliar panel multigraphs. Each design has more than 56 sewn endpoints. Removing this limit admits 22 under the 23 × 14 grid. Of the remaining 20, three violate panel count alone, ten violate width alone and seven violate both. Sharing the same 322 edge positions across panels and removing the sewing cap admits all 42. This meets the registered threshold to use pooled positions for the next image experiment. The constants are a capacity probe inspired by one configuration of SewFormer. These numbers do not measure that model's accuracy.

| Group | N | Grid with 56 | Pooled with 56 | Grid alone | Pooled alone | Exact round trips |
|---|---:|---:|---:|---:|---:|---:|
| Train | 10,000 | 3,746 | 5,001 | 7,243 | 10,000 | 10,000 |
| Development | 500 | 193 | 265 | 366 | 500 | 500 |
| Unfamiliar contours | 111 | 15 | 17 | 74 | 111 | 111 |
| Unfamiliar multigraphs | 42 | 0 | 0 | 22 | 42 | 42 |

On the 500, relaxing the sewing cap first restores 173 designs. Pooling then restores 134. Changing the allocation first restores 72, after which lifting the cap restores 235. These are nested comparisons on the same designs. The 111 and 42 are subsets of the 500. Training maxima were 37 panels, 37 edges on a panel, 216 edges in a design and 184 sewn endpoints. Development maxima were 36, 37, 188 and 150. The compiled streams used at most 248 and 222 actions respectively, including panel separators and termination. A future prediction with up to 322 edges can still overflow the 320-action compiler or exceed the live pointer limit. Count those as failures.

## Information and checks

The audit retains panel order, boundary origin and cyclic direction, and removes names. Each free edge gets a position. Raw training quantities are decoded from their stored logarithms without clipping or replacing them with bundle medians. Development commands are read from the independent declarations. Each round trip uses supplied end, role and pair scores. It checks the ordered operands, flip, operation, direction and value for every stitch as well as panel sizes. We also compared the reconstructed training action streams to the original streams. Equality sources follow operand order. For directed instructions the donor is the source and one separate bit restores operand order.

The decoder first solves placement of boundaries and endpoint roles separately. It then maximizes the sum of pair compatibilities given those roles. These steps can disagree when scores are learned. Exact recovery under supplied scores says nothing about this error, coordinate accuracy, sewability or inference cost. Removing the fixed widths still leaves an order prior. No reserved outcomes were read.

## Replay

Use the environment described in [S507](panel-tail-results.md#replay). Keep input rows, per-design checks and training shards on the server. Rows 1–8 of each split form the pilot. Each remaining development record carries a disjoint stride of 492 through training rows 9–10,000. For a new output directory first run without flags, then with `--published` alone, then with `--full` alone. The last command below rechecks the archived result and the published table.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider --tb=short tests/test_packed_seam_queries.py
"${cpu[@]}" -m experiments.structure.audit_packed_queries "$star" "$paired" "$refs" "$data" --full --published
```

Full receipt `ecc2265d0e134e9769d36c40c49a788294970c806dbf2de0dccd8651fb54363a`.
