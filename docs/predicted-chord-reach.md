# Do the extra seam solutions survive predicted instructions?

[Reference diagnostics](gather-chord-reach.md) on 303 nonmodal designs gave 52 with at least one complete correspondence. Their reference-assisted union rose from 19 to 23 at 10 mm and 38 at 20 mm. At 40 mm Program lost more than .005 mean stitch F1. Test only 10 and 20 mm with predicted instructions. These are development comparisons. Preserve the E1 study and its original solver.

## Inference

Run on all 500 archived images. Geometry with Procedure (G) and Program with Emitted (E) are autonomous single-generation systems. Program with Procedure (P) holds Program drawings fixed. Keep every drawing, predicted stitch and operation. Inputs are the sealed raw outputs, original projections and their self-checks only. Never consult a reference declaration, independent assignment or group in choosing an update.

* Local10 is the frozen endpoint step.
* Cone10 retains Local10 when it passes its own structural, cutting and directed checks. Otherwise use the [shared chord solution](gather-chord-reach.md) from the original drawing if it passes those checks at or below 10 mm. Keep Local10 on failure.
* Local20 also retains accepted Local10 results. Otherwise try a second 10 mm endpoint step on the first result. Use it only if it passes the same checks. The two-step vertex L1 path budget is 20 mm.
* Cone20 retains accepted Local20 results. Otherwise try the new construction from the original drawing up to 20 mm. The chord model changes controls as well as endpoints. Use one shared construction with 20 mm limit and classify its measured displacement at both caps. An infeasible independent length interval at 20 mm may skip the construction. Failure to return a solution does not establish impossibility.

This is an additional solver with extra computation. Use one policy per drawing for primary comparisons. Secondarily repeat the [smaller movement selector](redraft-ties.md) on G and E (Native) and G and P (Lookup). These consume both generations. Save the decisions on ranks 1–8 and then 1–500 before joining independent references.

## Evaluation

Compare each proposed solver to its local control at the same cap. Recheck the actual projected curves and unchanged addresses. Reuse archived grades for unchanged candidates. For changed ones evaluate T2 against the frozen initial assignment, including equality fallback, direction, cutting, rematching, IoU and stitch F1. Verified requires all directed reference residuals at most 3 mm, initial completeness, T2, valid cutting and the same complete directed correspondences on rematching. Joint adds all reference instructions recovered and all own operations satisfied. Include all rejections, no matches, repairs and harms. Report all 500, the 303 nonmodal references, the 111 unseen signed contours and 42 novel graphs. Report paired design and contour-group intervals with the prior 10,000 resamples and seed 1212.

The main test is E versus its own local control, separately at each cap. Require strictly more Verified and at least as many Joint on all 500 and on 303, positive lower 95% design and topology-group bounds on full-set verification, no more cutting failures and no IoU or F1 loss above .005 on all 500. Compare G and P separately. Do not claim an advantage of the predicted program unless E beats both lookup arms on Verified and Joint with positive paired lower bounds for verification and the same fidelity protections. Require a verified novel design for a transfer claim. If more drawings satisfy predicted operations without verified gains, check whether the accepted drawings were incomplete, had incorrect types or amounts, or lost correspondence.
