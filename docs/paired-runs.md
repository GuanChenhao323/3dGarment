# Can changing seam subdivisions explain graph errors?

A garment may use two matching segments for the same continuous join where another representation uses one. We test this explanation on the same frozen [panel candidate lists](panel-quota.md). Original exact-graph, geometric matching and whole-design scores remain unchanged.

## Motivation and implementation evidence

[Cao et al.](https://cao-cong0.github.io/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/) learn separate fields for the panel boundary and seam endpoints. In one [released inference path](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/blob/cf5804937361de55e9ba95213d7224ac0d6550bf/Pattern_extraction/src/infer_stitch_simulate.py#L1077-L1102), edge splitting precedes assembly. The [matching routine](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/blob/cf5804937361de55e9ba95213d7224ac0d6550bf/Pattern_extraction/utils/patterns.py#L960-L1000) inserts vertices until the paired mesh index lists have equal cardinality. Its stopping criterion concerns sampling density. A test of the two physical arc lengths and a directed gather ratio requires separate information.

[Wang et al., Section 4](https://arxiv.org/html/2607.21213v1) reconstruct seam correspondences on supplied panels and align multiple segments by relative boundary position. Our generators must choose the panels, locations and pairs. Our [data card](data_card_freeze.md#3-multi-edge-seams-d-033-measured-on-the-20k-build) describes how a single program instruction can produce multiple edge pairs. Adjacent pairs can also carry different instructions.

## Diagnostic

We consider a seam between distinct panels. The next edge on the first panel must be paired with the next edge of the second panel for equal orientation, or its predecessor when flipped. The flip must agree. Under this condition we merge both corresponding runs, keeping self seams separate. We include wraparound and fully sewn rings. We compare the resulting cyclic graphs under panel permutation, renaming and rotation. We independently toggle the existing collapse of free runs. These four comparisons do not use lengths or curve types. They intentionally ignore information that could matter in manufacture.

## Which structural agreements depend on segmentation?

[Subdivision counts](../reports/paired_runs.csv) use 500 development images. Native and Order use the same Local candidates. Candidate counts permit any prediction in the list. Each selector returns one drawing per image.

| Comparison | All lists | Native | Order | Unseen lists | Native unseen | Order unseen |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 298 | 183 | 185 | 9 | 2 | 2 |
| Collapse free edges | 358 | 266 | 277 | 32 | 8 | 16 |
| Collapse paired seams | 311 | 190 | 193 | 11 | 3 | 3 |
| Both | 375 | 276 | 289 | 37 | 9 | 18 |

The extra 12 Order agreements after collapsing both kinds of runs instead of free runs alone have zero complete geometric correspondences. On the 111 unseen designs, only one of the 14 newly count-correct lists in the quota experiment contains a match under joint collapse. Most missing graphs still need other changes.

In the references, 919 runs contain 1,838 sewn pairs across 232 designs. Among them 368 runs mix different relation types and 370 differ in type, side or scalar parameter. We compare actual stitched addresses. There are 142 additional equality declarations between unstitched edges in 34 designs. The [harvest specification](harvest.md) permits standalone projected relations. We do not infer provenance for these individual declarations.

## Is a single local ratio feasible?

![Illustrative bounds and empirical local successes](../paper/local_allocation.svg)

Rebuild the figure with `python -B scripts/plot_local_allocation.py`. Its first three panels are synthetic. The final panel uses the aggregate table.

Suppose two panels meet across several consecutive segments. We ask whether a common ratio of the local arc lengths on panel A to panel B can satisfy every reference declaration. A single total ratio for a whole join does not prescribe how the excess is distributed. Our test is specifically about constant local ratios.

Write U for the declared first length and V for the second. At tolerance e, the allowed lengths obey

$$l(V-e) \le U \le h(V+e).$$

The coefficients (l,h) are (1,1) for plain sewing, (1,1+r) for ease of at most r, and (r,r) for gathering at ratio r. Let u and v be prescribed positive lower bounds, with no upper bound. Fixing t = U/V, the smallest possible V is max(v,u/t). Because residuals are homogeneous in length, feasibility at that minimum is necessary and sufficient for this segment in a length-only model. Substitution yields

$$\max\left(l(1-e/v),\frac{lu}{u+le}\right) \le t \le \min\left(h(1+e/v),\frac{hu}{u-he}\right).$$

The last upper bound applies only when u > he. Invert the interval if the declared first segment is on B. Intersect intervals across the run. This relaxation allows each segment independent lengths and ignores vertex sharing. Empty intersection rules out a common ratio under the stated floors. Nonempty intersection leaves geometric feasibility open.

With floors at half of each reference arc length and e = 3 mm, [128 runs](../reports/run_ratio_bounds.csv) have empty intersection. They occur twice each on 64 designs. All pair a plain section with a gathered section, all pass the original segment-wise residual test, and all have a boundary tangent turn of at most 15 degrees on each side. The smooth and individually passing subset has 500 runs in 194 designs. At floors of 80%, 90% and 100%, the same 128 runs are infeasible. A second implementation bisects the original seam residual function on either side of a feasible per-segment ratio and reproduces the decisions at all four floors. These are development-set properties, independent of generator accuracy.

## Does localizing the request matter on generated patterns?

We follow all 128 reference runs through the original image-only Plain search and independent closure. Each of the 64 affected designs has exactly two such runs. A run passes only if both pairs are matched at the original addresses and both directed residuals are at most 3 mm after solving. Missing pairs fail. Of 128 runs, 117 were fully matched and remained adjacent on the generated patterns. The [fixed-address transfer](../reports/run_transfer.csv) found 12 successful runs without projection, one after an equality solve and 11 with a rule inferred by thresholding the unclosed lengths. Separate predicted the correct types and donor sides on all 117 matched runs. Measured did so on 116.

We test a stronger control than equality. For each compatible run in the generated drawing, choose consistent panel sides A and B. On segment i let wᵢ be the sum of both original arc lengths, and let rᵢ be the predicted A/B ratio, inverting the predicted gather ratio when B supplies the extra material. Equality gives rᵢ = 1. The local program implies a target share sᵢ = rᵢ/(1+rᵢ). Replace sᵢ by its wᵢ-weighted mean within the run. Each segment then requests the same ratio of share to complementary share. We allow positive ratios arbitrarily close to one, with no clipping to the generator's minimum gather factor. The control preserves the two target sums under this allocation, verified independently at every run. It does not constrain the realized total lengths after solving. Both arms begin at identical vertices and retain the same 10 mm displacement limit.

| Predictor | Runs passing locally / 128 | Uniform / 128 | Both runs pass locally / 64 | Uniform / 64 | Complete and directed locally / 500 | Uniform / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Margin | 108 | 0 | 52 | 0 | 85 | 64 |
| Separate | 109 | 0 | 51 | 0 | 84 | 63 |
| Coupled | 108 | 0 | 50 | 0 | 84 | 63 |
| Measured | 113 | 0 | 54 | 0 | 82 | 62 |

[Paired results](../reports/run_pool.csv) count designs as the sampling units. Separate improves the two-run test by 79.7 percentage points (95% paired bootstrap interval 68.8 to 89.1) on the deliberately selected 64 designs. These runs were selected because a common local ratio conflicts with their declarations. This contrast measures whether a predictor can exploit that distinction on generated edges. It cannot estimate an average benefit on arbitrary garments. Nor does it establish an advantage for explicit program labels over inferred labels. On the seven affected designs with unseen contour graphs, Separate passes both runs on two, but none of the 111 unseen designs achieves complete directed success under either version of Separate. Full verification additionally checks cutting, rematching and T2.

## Reproduction

Start with the [quota protocol](panel-quota.md#reproduction) and the blind projection from the [common start experiment](common-start.md#reproduction). Set D to a new directory under the server home. None of the inputs to the pooling script contains reference-based assignments.

```bash
run_both scripts/audit_paired_runs.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$I/propose" "$Q/blind" "$Q/grade" "$D/runs"
run_both scripts/audit_run_ratios.py "$PAIR" "$REF" "$D/runs" "$D/bounds"
run_both scripts/check_run_transfer.py "$PAIR" "$REF" "$D/bounds" "$H/draw" "$H/grade" "$J/blind" "$D/transfer"
run_both scripts/project_run_pool.py "$H/draw" "$J/blind" "$D/pool"
run_both scripts/grade_run_pool.py "$H/draw" "$H/grade" "$J/blind" "$D/transfer" "$D/pool" "$D/grade"
run_both scripts/rematch_run_pool.py "$PAIR" "$REF" "$H/draw" "$D/pool" "$D/grade" "$F/grade" "$D/rematch"
run_both scripts/compare_run_pool.py "$D/grade" "$J/grade" "$D/rematch" "$D/whole"
```
