# Can a drawing detect its own panel assignment risk?

[Crossing the evaluation maps](paired8-panel-switch-results.md) localized a drop in stitch F1 to panel assignment after projection. The true panel match is unavailable at prediction time. Test whether the projected drawing still identifies its own raw panels, using the original 500 paired development predictions. Compare Program with Emitted (primary) and Geometry with Procedure (replication on the same images). No new training, inference, reference geometry or access to per-design outcomes for the decisions. No changes to the reserved evaluation.

## Blind decisions

For a projected panel i and a raw panel j compute the original centroid-aligned symmetric Chamfer cost in mm. Use the frozen 2 mm sampling. The diagonal pairs a panel with its own initial version. Keep the projected coordinates unless the chosen guard triggers, in which case restore the entire raw drawing, retaining its stitch list and predicted instructions. Ties within 0.000001 mm do not trigger.

* **Assignment** (primary) restores if the best bijection is strictly cheaper in total than identity.
* **Nearest** restores if any projected panel is strictly closer to another original panel than its own.
* **Own** restores if any of the generated instructions on the projected drawing misses the original 3 mm residual tolerance. This is a simple baseline for refusing incomplete repairs. It does not access the target.

Record motion and own compliance for both choices. Never treat a generation rejection as a successful restoration. Use the first eight cases before all 500, check the stored input receipts and seal all decisions before joining to grades. Keep records on the server.

## Assessment

Reconcile the original geometric map changes, observed F1 and T2 counts. Compare flagged and missed changes and the number of changed-map F1 losses found. Report T2, verification, three-part Joint, cutting failures, IoU, stitch F1, flip-aware F1, own compliance and the paired changes for each policy. Retain all rejections with zero success and fidelity. For a returned raw drawing use its actual raw grade, the original instruction recovery at the fixed initial addresses and the raw residuals under the same requests. Count the fraction of assignment changes avoided. Include paired descriptive 95% intervals (10,000 design resamples, seed 1212). The two adapters share images.

For another experiment with Assignment or Nearest require at least .003 mean F1 recovered on Program, a positive lower bound, no net loss of T2, verified, Joint or own compliance, no additional cutting failures in total, and nonnegative F1 change on Geometry. The gain should also exceed Own on Program or retain more verifications. If neither passes, retain the original projection and distinguish missed assignment changes from unproductive restorations. A change to evaluation alone cannot meet this test.
