# S110. Propagating a pinned panel resize across a generated garment

The [8B permission screen](program-ease-edit-results.md) asked whether one can leave every other panel unchanged. The [one-edge response](locked-edge-results.md) found measured ratio a strong competitor on matched reader disagreements. [Refashion Studio](https://arxiv.org/html/2510.11941v1) propagates gathering changes to adjacent seams. We test a whole-panel edit on independently generated sewing graphs. A predicted ease instruction might let us avoid moving neighboring panels when preserving an exact measured ratio is unnecessary. Independent contraction in [S107](pose-prior-results.md) broke previously valid seams. This study uses the original, unmodified 8B archive and a new edit objective.

## Frozen parent and intervention

Reuse the 59 independently verified Program drawings after the equality projection that drew on neither emitted nor retrieved requests. This retrospective cohort is selected by independent verification, with 441 unavailable out of 500. The selection mask is the sole evaluation information used to dispatch predictions. Keep all 888 registered proposals, including zero spans, failures and edits that already pass. Do not infer generalization to all 500, gather-heavy designs or new topologies. The first eight original ranks contain no eligible parent. Run the first eight eligible parents, then all 59 while retaining the 500 input records and verifying the pilot. Before reading independent requests or per-edit labels, seal every output for all policies.

Reuse the same axis resize on each stitched panel, both axes and signs, changing vertex span by 5% up to 10 mm per vertex. Pin the entire edited panel including the vertices that did not move. Other panels can move at most 10 mm L1 per vertex from the common parent. Preserve all control points, stitches and addresses. A zero span is unavailable, a cutting failure on a pinned panel cannot be corrected. The test concerns the original assigned requirements throughout an edit. We do not rematch, use the reference at inference or assign any fit or simulation credit.

## Controls and method

- Hold leaves all other panels unchanged.
- Ratio transports the parent length ratio with 0.01 mm tolerance on the shorter side. This is a geometric rule and the primary control.
- Loose transports the same ratio at the ordinary 3 mm tolerance.
- Equal applies equality at 3 mm.
- Emitted and Lookup execute the respective complete original program at 3 mm. If a command already fails on the common parent, retain the measured Ratio rule for that seam instead. Apply the same safety check to Equal.
- Release uses Ratio except where the emitted request is ease and the parent passes that directed interval. There it allows the declared range with 3 mm tolerance. This is the proposed response.
- Retrieved uses the same release rule with the lookup as source. Reverse uses the opposite ease direction from Emitted with the same parent check.

Use the same joint linearization for all responses. Permit motion on all unpinned stitched endpoints except those incident to circular arcs. Optimize total linearized excess with a 0.02 penalty per mm of L1 displacement from the parent. Include inequalities for all seams, including satisfied seams. Use a 0.01 mm internal margin for ordinary requests. Re-evaluate nonlinear lengths at scales 1, 1/2, 1/4 and 1/8. Require strict reduction of excess above the stated tolerance, no degeneration and no newly violated own requests. Stop on compliance, no improvement or after three iterations. Keep the last accepted coordinates. Record unresolved cases. This is a local procedure without a global feasibility guarantee.

## Decision

After sealing, recheck each proposal against the earlier screen including every address, cut, zero span and original approval. Success requires an available exact pinned edit, no cutting failure, the motion cap and all independent directed residuals within 3 mm. Count own compliance separately. Report recovered and spoiled Hold edits, motion outside the pinned panel (sum of vertex L1 changes per attempt, zero for unavailable edits), intact successful edits requiring no extra motion and failures. Summarize both totals and equal-weight parent means. For paired comparisons bootstrap whole parents and separately whole named stitch graphs 10,000 times with seed 1212. Examine the estimates on common successes for motion as well. Do not pool edits as independent draws.

Advance Release to a wider check only if it has no fewer independent passes than Ratio by both total and parent mean, reduces mean unpinned movement on common successes, and exceeds Retrieved in parent mean success or saves movement at equal success. Report all contrasts and uncertainty, including results against Loose and Equal. If measured ratios preserve more valid edits, diagnose whether wrong permissions or solver limitations account for the loss. No E1, tuning on this cohort or change of paper objective.
