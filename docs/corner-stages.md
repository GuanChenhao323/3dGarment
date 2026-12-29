# S272. Does a requested seam survive drawing and closure?

[Training and evaluation protocol](corner-requests.md) · [Replay](corner-requests-replay.md) · [Independent length audit](../experiments/structure/audit_corner_stages.py) · [Counts by stage and command](../reports/corner_stages.csv)

These measurements concern **the generator's own requests**. Across the 500 image-generated layouts each policy issued 14,004 commands. They name the same stitches. The checker can evaluate a request on the predicted pair without knowing whether the pair belongs in the design. It cannot infer target correctness from that measurement.

| Policy | Unclosed vector errors | Target errors | Errors after closure | Final errors | Whole designs meeting requests before solve | After solve |
|---|---:|---:|---:|---:|---:|---:|
| Free, image | 9,899 | 9,899 | 9,887 | 2,873 | 0 | 143 |
| Signal, image | 7,515 | 7,515 | 7,534 | 949 | 2 | 308 |
| Late, image | 9,899 | 0 | 368 | 122 | 391 | 475 |
| Coupled, image | 8,683 | 0 | 354 | 113 | 411 | 477 |
| Coupled, lookup | 8,767 | 0 | 269 | 115 | 428 | 479 |
| Coupled, equality | 9,158 | 0 | 345 | 108 | 408 | 480 |
| Coupled, lookup drawing with image requests | 9,077 | 1,225 | 1,436 | 1,080 | 224 | 267 |

## What changes at each stage?

The unclosed vectors come after the learned correction and before any explicit length allocation. Signal reduced errors here but the target for each side remained its individual prediction. Late instead retained the original Free vectors and supplied a shared target for the two edges. The targets passed on every join. The generator then had to realize these lengths while closing each panel and keeping the predicted curve parameters. Of the 354 errors introduced at this step for Coupled with image instructions, 136 were equalities, 54 were ease and 164 were gathers. No error changed status on remeasurement of the serialized drawing. The common bounded solver repaired 241 errors without introducing a new violation of these commands. It left 44 equalities, 17 ease and 52 gathers above 3 mm.

The final row uses lookup to allocate lengths but measures the image requests from the first column onward. It executes these image requests in the final solver. The 1,225 target failures therefore measure disagreement with the substituted set. The identical lookup targets had no errors against the commands that generated them.

**Interpretation.** Explicit allocation accounted for most of the improvement over Free in satisfying the generator's instructions. Training with allocation increased whole-design self-compliance by 20 before final projection and two afterwards relative to Late. An all-equal model satisfied its own instructions on three more designs than Coupled with image requests. This comparison cannot select a better garment generator. Only an independent reference can test whether the prescribed operations and target geometry are correct.
