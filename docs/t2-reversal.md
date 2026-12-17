# Why can a model lose T2 while gaining verified designs?

This is an exploratory explanation of the [feedback comparison](closure-feedback-results.md), motivated by the observed results. Freeze all 500 predictions and scores. Compare Feedback with equality under the same compensation algorithm. Keep the original assignments, independently transferred rules and all T2 decisions. Do not rerun generation, move any vertex or relabel any stitch.

Stratify designs by complete initial correspondence under both, neither, or one method. Count paired gains and losses for T2, strict and verification. On final coordinates replay T2. Distinguish matched failures, failures on the unmatched equality fallback, structural failures and missing coverage. Allow overlapping causes. Count a failure as attributable solely to the fallback only when every failed check is on an unmatched pair, all stitches were tested and at least one matched. Separately check when both methods have the same initial assignment.

Use the existing pilot of 16 before all 500. If unmatched-only failures account for a majority of the 85 losses against equality, first address how to generate the missing correspondences. Otherwise identify the dominant measured source of the discrepancy. Retain the prespecified T2 and report the sensitivity only as a diagnostic. No reserved examples or changes to the original evaluation.
