# Should we learn to choose a construction schedule?

The [four timing controls](typed-construction.md) and [four allocation controls](supported-rematch.md) share image, free contours, stitch addresses, final predicted instructions, closure routine and final motion budget. A selector could pick one schedule for each design. Is there enough diversity among successful schedules to justify training it? Fix this diagnostic before reading the two full independent grades.

## Bound and blind control

Evaluate the four original timing policies, the six that differ only in initial ease (Early, NoEase and the four new variants), and all eight together. Reuse complete independent scores. For each set, report how many of 500 development images pass on at least one policy and on every policy. Report the strongest single fixed total, with ties resolved by the order NoEase, Early, EqualStart, SeparateStart, Supported, Uniform, Role, Frequency. The union uses references and can choose differently for each metric. It is only an upper bound on choosing among these saved outputs. Keep the original 111 unseen signed contours separate.

For joint success, a necessary condition available without a reference is successful execution with clean cutting and compliance with the predicted program. Verify these two facts directly from the sealed output geometry and instructions before reading any grade. Preserve the original solver status. As a blind fallback, use NoEase unless it fails this condition, then try the other eligible policies in the same fixed order. If none is eligible, keep NoEase. Do not use matching, independent T2, reference lengths or a score learned on this development set. Seal this choice on pilot ranks 1–8 and 113–120 and on all 500 before merging the two full grades.

## Decision

Within each set, report the total joint opportunities beyond NoEase and beyond the blind fallback. Attribute each remaining opportunity to agreement or disagreement with the passing candidate's initial edge correspondence. Also report verification, cutting failures, IoU and stitch F1 for the fallback, retaining all inputs. Check that the fallback never loses a joint success against NoEase.

Only consider training a schedule selector if at least five further joint successes (one percentage point of the full split) remain available beyond both the best fixed policy and the blind fallback in the eight-way union. If the bound falls short, return to the common graph and predicted instructions. If the bound clears this exploratory threshold, examine which input features distinguish the ambiguous cases using training data only before proposing another model. An opportunity on a changed correspondence alone is weak evidence for a benefit in geometry. Count it separately.
