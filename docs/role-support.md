# S307. Can training support identify where to override a predicted seam command?

On [the same Program drawings](shared-targets-results.md) the emitted commands verified 76 whole designs compared with 73 for Procedure, yet gave 5,840 local passes against 5,950. The earlier same-donor experiment borrowed a number only where both sources agreed on gathering. We test a different intervention on the generated type and donor. We ask whether an image-specific deviation from a training vote helps when the training bank itself contains evidence for that role.

## Fixed information and choices

Use the existing 500 development generations of Program from the paired 8B study, including its 32 rejections. Reconstruct a five-class histogram of roles (equality, either ease donor, either gather donor) at each existing Procedure key from the 10,000 training records. Use exactly its fallbacks and orientation rules, including skipping ties in the anonymous representation. First verify counts and winning classes on the 128-record pilot. Require agreement with the original table on the full training data and replay the archived lookup at every valid development address.

* Emitted and Procedure remain the archived single-source policies.
* Supported starts at Emitted. At a disagreement in type or physical donor, keep the entire emitted command if its role occurred at least once at the most specific available training key. Otherwise replace it with the entire Procedure command. If no key is available retain Emitted. Where roles agree keep the original numerical prediction, even if the lookup suggests another number.
* Shift rotates those replacement flags left by half the number of disagreements rounded down, within each drawing in sorted address order. It uses exactly the same number of replacements, drawn from the same two sources. A drawing with a single disagreement or an invariant mask gives no leverage on placement.

All methods start from identical generated boundaries and addresses. Apply the original guarded endpoint step with a 10 mm per-vertex L1 budget. Reuse solved variants only on identical command lists. Verify the original solve on the pilot. Check eight blind predictions then all 500 before accessing independent grades. Do not change the reserved test or use S305 outcomes.

## Checks and decision

The primary contrast is Supported against Shift on correct local passes per 14,266 reference stitches. Reuse the [original local definition](shared-targets.md), including stable correspondence, direction, parameter, reference and own compliance. Keep missing and failed cases. Report all four policies on T2, verification, Joint, IoU, F1, harms, exact instruction recovery, local passes and their split by reference operation. Compare Supported to both single-source controls. Record the number of different masks, the number of changed operations and which roles were replaced. Include design-paired and contour-clustered uncertainty. These are exploratory data, with no claim of independent confirmation.

A selector merits a new end-to-end test only if it beats both single sources on local passes, improves on Shift with a positive lower 95% contour-resampling bound, and retains at least the stronger single-source Verified and Joint counts with no new solver failures. If it beats Emitted on local passes but loses whole programs, check whether it vetoed useful deviations or introduced problems on unchanged neighbors. If it cannot separate from Shift, avoid treating training support as a reliable indicator. A mixed policy uses both readers and cannot demonstrate an advantage for the standalone generator.
