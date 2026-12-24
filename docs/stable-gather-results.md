# A local advantage on gathers away from 1.10

[Protocol](stable-gather.md) · [First failures](../reports/stable_gather_counts.csv) · [Paired changes](../reports/stable_gather_pairs.csv) · [Structure intervals](../reports/stable_gather_clusters.csv) · [Protected gains](../reports/stable_gather_gate.csv)

The [whole-garment comparison](neutral-lookup-results.md) found 85 signed verifications with both Late and Local. We then asked whether the methods succeeded at the same reference seams. All 14,266 target stitches count, including missing predictions. The primary family is the 2,463 gathers whose declared ratio differs from 1.10. Of these, 1,314 lacked an initial match under every policy.

| Policy | Correct instruction | Instruction and target length at original address | Stable length with correct flip | Strict local pass |
|---|---:|---:|---:|---:|
| Equal10 | 0 | 0 | 55 | 0 |
| Local | 57 | 45 | 77 | 35 |
| Fixed | 30 | 14 | 55 | 11 |
| Late | 159 | 103 | 124 | 86 |

The middle columns test different properties. A strict pass requires **all** of them and compliance with the proposed instruction. It preserves the original ordered target addresses after rematching. It is possible on an otherwise unsuccessful garment. The denominator stays 2,463. Late passed 3.49% of these gathers. Even among its 159 correct instructions only 86 passed every local check.

## Paired effects on the 500 development images

| Late versus | Seam gains / losses | Designs with more / fewer | Difference per design (95% interval) | Protected design gains / losses |
|---|---:|---:|---:|---:|
| Local | 67 / 16 | 34 / 11 | +.102 [.047, .160] | 22 / 3 |
| Fixed | 82 / 7 | 40 / 5 | +.150 [.090, .219] | 20 / 3 |

Intervals resample 325 target structures. Counts per million designs in the cluster CSV are scaled means, not success probabilities. A protected gain requires at least one new strict pass in this family, no lost strict pass in this family, no lost stable length pass in any family, a valid solve and no new garment-level cut failure.

Both local comparisons passed. The effect has limits. On the 129 gathers at 1.10, Late gained one strict pass and lost eight against Fixed. Relative to Local it lost seven stable ease passes on balance. On the 961 other-ratio gathers in unfamiliar contours Late passed 24, Local 17, Fixed seven. On the 508 in the nested novel-graph subset the counts were 16, 15 and three. None of these neutral projections verified an entire unfamiliar garment. The local evidence cannot establish generalization of whole patterns or replace the reserved primary comparison.

## Replay

Implementation `8fd82c5a`. Pilot `8442f5691c2fdeb736d0d4dc265e7490c811648c68822912c9338931d542b742`. Full receipt `68ec852e889ef80340e129908fd6a0a1181ef07561d77ed87385d3be3832be16`. Use `python -B -m experiments.structure.stable_gather "$star" "$paired" "$refs" --published` for full replay. For table-only verification, run `python -B -m experiments.structure.verify_stable_gather "$star"`. This restores the zero-default counters used at generation for families with no reference stitches. It rejects incomplete nonempty counters. The first direct reaggregation of plain JSON dictionaries raised a missing-key error on an empty family. Restoring the original counter type reproduced all four sealed tables byte for byte.
