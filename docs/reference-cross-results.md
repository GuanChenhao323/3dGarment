# Checking the target at its own seam addresses

[Protocol](reference-cross.md) · [All four combinations](../reports/reference_cross.csv) · [Cutting flags](../reports/reference_cut_reasons.csv) · [Code](../experiments/structure/reference_cross.py)

The [full coordinate swap](boundary-swap-results.md) recovered all nine signed matches in the supplied-profile subset. Only two also passed the cutting and length tests. The same seven failures were present on the original reference geometry at its own addresses. One design failed only the sharp-corner check, three failed only the length test and three failed both. Of 518 seams, eight equalities and 18 gathers exceeded 3 mm. No ease relation failed. All four cuts flagged a spike. In this subset neither encoding nor assigning the copied geometry caused a single change in seam or cut status.

We matched all 500 frozen IDs to the three archived validation shards. For each reference we checked T1 and tested every independent declaration at its original pair of edges before optimization. We applied the same tests after encoding and decoding. The original here is the harvested shard representation. These checks do not evaluate physical garments.

| Target geometry | Designs | Cut only | Length only | Both failures | Both checks pass |
|---|---:|---:|---:|---:|---:|
| Harvested | 500 | 40 | 154 | 58 | 248 |
| Encoded | 500 | 25 | 161 | 50 | 264 |
| Harvested, new panel graphs | 42 | 5 | 15 | 13 | 9 |
| Encoded, new panel graphs | 42 | 4 | 18 | 10 | 10 |

Among 14,266 stitches, 664 exceeded 3 mm on the harvested patterns and 652 on encoded references. Geometry encoding resolved 22 failures and introduced ten. Changing only the numeric parameters to their rounded values caused zero individual pass transitions on either geometry. The number of designs with a cutting failure fell from 98 to 75. Combining cutting and length, 18 designs gained a pass and two lost one. All 192 full-copy checks (177 image plans, six with supplied totals and nine with supplied degree counts, overlapping) agreed with direct evaluation of encoded references on both cutting and combined status.

**Interpretation.** A model that exactly reproduces the encoded drawing can still fail these engineering checks. A different drawing can meet the intended relation more accurately, so 264 is not an upper bound on generation. Evaluate shape fidelity, instruction recovery and execution separately. Preserve all inputs in generation rates and leave the reserved primary protocol unchanged. In particular a pass here is the conjunction of T1 and all addressed lengths. It differs from the main T2 endpoint.

## Reproduction

Run `python -B experiments/structure/reference_cross.py "$star" "$paired" "$refs" "$shards"` on the server with the frozen validation shards in the private outputs tree. Append `--published` for replay. The source hashes, pair-level crossings and failure locations remain on the server. Counts in the cutting table overlap across checks. The copy columns count plan evaluations present for the selected IDs, so one design may contribute several comparisons.

Code 8bbe719a. First 085c21fd5d1067901f98ff0bb5d29ec5677b0083278c5f56930cd4b3cdd5ff4a. Full 504be25bc8205f04ddc4508d5d99373d462ab8299e2dfe54d316108a45085bbd.
