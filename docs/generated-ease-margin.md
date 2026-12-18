# Does a common ease margin help on autonomous 8B drawings?

[Six transitions](program-number-results.md) after substituting Prior showed failures associated with ease. This exploratory follow-up checks whether an [existing refinement](paired-amounts.md) transfers from supplied patterns to autonomous drawings. We do not choose cases by label or alter the reserved protocol.

## Paired control

Use the same first eight and then all 500 development inputs with archived independent drawings and the original projection. Run one additional step of `refine_directed_ease.refine` with fixed first-pass instructions on each of four policies.

* Geometry + Procedure and Program + Procedure use the training-only address table on each generator's own output.
* Program + Emitted and Program + Prior use the original generated rules and the numerical substitution, respectively.

Each policy may move endpoints adjacent to its predicted ease seams with directed residual above 1 mm. Keep the existing 0.99 mm target, fixed arcs, total 10 mm L1 motion limit from the raw drawing, guards and backtracking. Save changed coordinates and explicit links to unchanged projections. No reference or assignment is available during this step. Seal both runs before grading. Equality alone has no predicted ease and is unchanged by construction.

## Endpoints and decisions

Use the original initial correspondence and independent rematching, 3 mm directed residual check, cutting check, T2 rules and three-way joint endpoint. Verify that all request scores and initial assignments are unchanged. Replay the pilot against archived baselines. Retain failures. Count changed drawings, own ease violations above 1 mm before and after, directed and T2 failures, verification and joint gains and losses, IoU and stitch F1. Check Prior on the six transitions as a diagnostic only. Compare policies on paired designs with the same solver. Report the ordinary generator comparison and the fixed Program drawing comparison. Gains that also occur for Procedure do not establish an advantage for learning instructions.

Call the extra step useful on a policy if it increases joint successes and does not reduce verified or T2 counts, introduce more cutting failures, or lower either mean IoU or F1 by over 0.001 absolute. The tolerance is an exploratory decision threshold, not an equivalence test. Reconsider Prior only if it also beats refined Emitted in joint count while meeting those same safeguards against refined Emitted. If gains are shared, retain this as a common solver control. If they are absent, avoid another margin sweep. In either case address blocked initial geometry separately.
