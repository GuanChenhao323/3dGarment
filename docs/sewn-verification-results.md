# S103. Do additional matches survive independent checks?

[Protocol](sewn-verification.md) · [All seven policies](../reports/sewn_verification.csv) · [First failures](../reports/sewn_failures.csv) · [Paired contrasts](../reports/sewn_contrasts.csv) · [Code](../experiments/structure/sewn_verification.py)

The original comparison verified 76 designs under both primary pipelines, with 61 shared. When unsewn edges were left out of assignment, the same frozen Program outputs verified on 84 images and the Geometry outputs with Procedure on 81. The **paired difference** was 14 gains and 11 losses on 500 development images. These are sensitivity results using the target’s sewing status. They leave the original scores unchanged.

| Policy | Original verified | Sewn verified | Original joint | Sewn joint |
|---|---:|---:|---:|---:|
| Geometry Equal | 65 | 73 | 34 | 34 |
| Geometry Length | 66 | 70 | 47 | 50 |
| Geometry Procedure | 76 | 81 | 63 | 67 |
| Program Equal | 59 | 67 | 32 | 32 |
| Program Length | 62 | 70 | 44 | 49 |
| Program Procedure | 73 | 81 | 58 | 64 |
| Program Emitted | 76 | 84 | 64 | 72 |

The absolute increase of eight verifications for Emitted also occurred for all three alternative policies on the same Program drawings. Comparing Emitted with Procedure on those drawings still gave five gains and two losses. Comparing with equality still gave 20 gains and three losses. Changing the matching rule can move the scores of several methods together. It did not establish a new advantage for predicting instructions during generation.

## Following the extra correspondences through projection

Among the 11 newly complete Geometry drawings, five failed T2 with Procedure. One further drawing exceeded the directed length tolerance. Five verified and four met the three-part Joint criterion. Among the 13 newly complete Program drawings, five failed T2 with Emitted. The remaining eight passed both verification and Joint. The [S101](verification-paths-results.md) subset with the right signed order accounted for one and five newly verified outputs respectively. No unfamiliar contour was recovered.

Both panels and projected coordinates are taken from the archive. The diagnostic matcher sees only the edges marked as sewn on each panel, using geometric cost to choose their correspondence. It sees no partners, operation type or direction. The [original independent grader](../scripts/grade_stitch_addresses.py) uses that mapping to transfer the reference program and recomputes the correspondence after projection. The endpoints in the summary table require a complete initial matching. Designs missing that prerequisite contribute zero, including rejected paths. The code replays the modified grader only on eligible drawings and checks archived panel IoU and compliance with the generator’s own requests.

The registered condition was met on Program. [The next check](free-intervals-results.md) asks whether the extra matches conceal a free interval between the wrong sewn edges.

## Reproduction

Use the [S102 environment](free-competition-results.md#reproduction) and the canonical 8B address study containing both `inputs/generated` and `grade/generated`. Set `address` to their common root. The isolated evaluation process temporarily replaces edge matching within a single call to the grader, restoring the original function on return. Run without `--published` for a fresh evaluation.

```bash
taskset -c 27 "$py" -B "$s/sewn_verification.py" "$star" "$Large/paired" "$Refs" "$Validation" "$address" --published
```
