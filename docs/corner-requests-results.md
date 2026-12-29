# S272. Learning to allocate seam lengths at shared corners

[Protocol](corner-requests.md) · [Reproduction](corner-requests-replay.md) · [Internal lengths](corner-stages.md) · [Scores](../reports/corner_scores.csv) · [Paired effects](../reports/corner_comparisons.csv) · [Decision](../reports/corner_gate.csv) · [Transitions](../reports/corner_transitions.csv)

**The largest improvement came from allocating lengths before closure.** The frozen vector model with this step at inference passed 95 of 500 designs jointly, up from 78. Learning the vectors through the same operation achieved 96. This one-design difference leaves the benefit of training through allocation unresolved. Coupled failed the decision criteria on cutting, pairing fidelity and the comparison with lookup.

## Same generated connectivity, different drawings

Height generated each layout from the target image. Every method kept its edges, partners, curve parameters and placement. Each used the same final 10 mm projection around its own generated coordinates. No generation, relation or solver rejection occurred. All evaluations include all 500. Verified requires complete matching, directed reference lengths, successful cutting, T2 and stable rematching. Joint additionally requires a complete correct program and satisfaction of the issued requests. The independent scores below differ from [satisfying the model's own commands](corner-stages.md).

| Drawing and execution | Complete match | Full program | T2 | T2 with complete match | Verified | Joint | Cut failures | IoU | Stitch F1 | Contour distance (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free, image | 189 | 96 | 111 | 89 | 83 | 78 | 73 | .7445 | .7693 | 16.74 |
| Free, lookup | 189 | 92 | 105 | 86 | 84 | 74 | 73 | .7442 | .7640 | 16.83 |
| Free, equality | 189 | 40 | 98 | 71 | 69 | 36 | 76 | .7424 | .7688 | 17.49 |
| Signal, image | 198 | 96 | 129 | 98 | 89 | 84 | 84 | .7435 | .7638 | 17.55 |
| Late, image | 195 | 97 | 166 | 118 | 106 | 95 | 88 | .7410 | .7698 | 17.05 |
| Coupled, image | 196 | 96 | 164 | 117 | 103 | 96 | 86 | .7436 | .7619 | 17.34 |
| Coupled, lookup | 186 | 92 | 150 | 110 | 102 | 92 | 73 | .7366 | .7518 | 18.17 |
| Coupled, equality | 192 | 41 | 231 | 102 | 100 | 41 | 90 | .7301 | .7498 | 17.97 |
| Coupled lookup drawing, image execution | 186 | 97 | 147 | 108 | 102 | 93 | 70 | .7365 | .7565 | 18.06 |

Neither Late nor Coupled changes the initial layout predictor. Late reuses the original vector weights and learned no new parameters. Signal learns the same sized correction as Coupled with the same local input, without projecting the predicted lengths during training or drawing. Both train on the actual program relations in 10,000 training examples. At evaluation the image, lookup and equality policies supply all commands. This leaves a possible training-to-inference mismatch. Coupled, image already passed 91 jointly before final projection. It corrected 66 reference violations on matched seams and introduced five. Rematching lost 101 matches and changed another 42.

## What changed on the same designs?

Each contrast uses Coupled image minus its control on 500 designs. The intervals are 2.5th and 97.5th percentiles of 10,000 paired resamples of 325 contour groups.

| Joint contrast | Gained | Lost | Difference in points | 95% interval |
|---|---:|---:|---:|---:|
| Free image | 19 | 1 | +3.60 | +1.78 to +5.61 |
| Signal image | 12 | 0 | +2.40 | +1.02 to +4.03 |
| Late image | 4 | 3 | +0.20 | −0.84 to +1.27 |
| Coupled lookup | 5 | 1 | +0.80 | −0.20 to +1.92 |
| Coupled equality | 57 | 2 | +11.00 | +6.49 to +16.33 |

Under lookup the Coupled model passed 92 jointly. Changing only the execution command on those coordinates raised this to 93. Using the image commands to draw the starting coordinates as well raised it to 96. The two contributions were +0.20 [−0.59, +1.14] and +0.60 [0.00, +1.35] points. The verified count against lookup increased by only one, with seven gains and six losses.

In the [retrospective breakdown](../experiments/structure/corner_transitions.py), 16 of the 19 gains over Free came from drawings that already had every command correct but failed execution or verification. Three initially lacked a complete assignment. One joint success and two other complete correct programs lost their assignment. All 96 correct complete programs on Coupled image passed jointly, as did all 92 on lookup. This ceiling concerns the particular initial matches. It gives no guarantee about a new drawing.

## Why T2 ranks equality first

T2 can pass with missing correspondences. Unmatched stitches use equality as specified in the [evaluation protocol](reserved-e1.md). The 231 equality passes included 129 with only a partial assignment. Coupled image had 47 such passes among 164. On complete maps, image led 117 to 102. The overall comparison favored equality by 67, while the complete-match comparison favored image by 15. Of the 97 equality passes failing T2 under image commands, 87 had partial correspondence under equality. We retain the original T2 and its denominator. The decomposition explains a disagreement between outcomes.

## Costs and coverage

Relative to Free, Coupled image lost .007354 in stitch F1, beyond the .002 tolerance. Cutting failures increased by 13 on net. Of the 26 newly failing designs, 23 had been clean on raw Free. Three had initial defects resolved by Free's solver. Thirteen failures disappeared. The raw Coupled drawing had 87 cutting failures and the final drawing had 86. No newly failing cut arose during the final projection from a clean Coupled input.

The 10 mm cap applies after generation. Across images, the mean peak change in a vertex from raw Free to raw Coupled was 57.732 mm in L1 and the largest was 961.731 mm. Late averaged 33.125 mm. Gains over Free cannot be interpreted as a better repair within one common displacement budget.

On the 111 unfamiliar contours Free, Signal, Late and Coupled use the same generated topology. Late passed six jointly and Coupled passed five, compared to zero for Free. Only two of the six Late successes and one of the five Coupled successes had the exact reference topology. All nine tested policies failed jointly on all 42 novel graphs. The experiment does not establish useful new connectivity generation.

**Decision.** Retain Free as the default. Keep Late as a necessary control for any claim about learning through allocation. Address cutting and initial correspondence. Where the program is correct on Coupled drawings, optimizing the last 10 mm alone has no room to add a joint success on this sample.
