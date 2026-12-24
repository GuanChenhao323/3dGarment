# Independent matching retained 25 of 57 additional fixed-map passes

[Protocol](timing-rematch.md) · [Counts](../reports/timing_rematch.csv) · [Paired outcomes](../reports/timing_rematch_pairs.csv) · [Fixed-map study](closure-timing-results.md)

The 500 image inputs yielded 177 exact discrete structures. For these we replayed each frozen initial drawing and its final projection under ordinary geometric correspondence. The matcher received neither the legal alignment nor a forced assignment. The four interventions after Baseline had access to the reference commands transferred using that alignment. The same program can disagree with the reference after independent matching. All 177 were valid in every arm.

| Arm | Fixed cut and length | Complete initial | T2 | Signed verified | Signed Joint | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 84 | 118 | 86 | 76 | 59 | 14 | .788050 | .882293 |
| Late | 102 | 118 | 99 | 89 | 89 | 15 | .788818 | .879131 |
| Amount | 126 | 119 | 114 | 101 | 101 | 15 | .789010 | .883043 |
| Gather | 159 | 121 | 129 | 115 | 115 | 16 | .789168 | .888585 |
| Full | 159 | 121 | 128 | 115 | 115 | 16 | .789453 | .888802 |

Full gained 26 signed verifications over Late with no losses. Complete initial correspondence gained seven and lost four. The fixed-map gains and the signed verification gains use different endpoints. Among the 57 designs that gained both cutting and length success under the fixed alignment, 25 passed signed verification and signed Joint under Full. Late passed neither on any of those 57. The 26th gain was outside that group.

**Why the other 32 failed.** All 57 satisfied the transferred instructions and passed cutting under Full. For 32 the geometric assignment on the initial drawing failed to recover every stitch. No design with complete initial correspondence in this group failed a later check. This identifies a disagreement between the geometry and sewing structure. It does not establish that the geometry is correct or that the matcher is wrong.

Of 59 designs lacking complete correspondence at Baseline, seven matched completely under Full and five passed signed Joint. Among four exact plans with previously unseen panel graphs, Full passed one. This is a privileged intervention on a selected subset. On all 177, the original predictor's 76 verified outcomes included 17 that missed full rule agreement. These remain failures under signed Joint.

**Decision.** Prioritize the consistency of panel and edge geometry with generated connections before training another numerical request reader. Use [independent rematching after the radius change](radius-rematch.md) to estimate how much follows from the envelope. The [image-only comparison](blind-radius.md) has its own 500-image denominator and decision criteria.

Run `experiments/structure/timing_rematch.py ROOT PAIRED REFS` with the frozen study paths. Append `--published` after publication to compare each case and both reports. Code 8b709a6c. Full receipt `f182b8c10b28c88402fcec81788f05a7e2baf8d78fe57453e93d8e19281c3327`.
