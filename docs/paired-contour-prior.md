# Can paired vertex constraints preserve panel identity?

The [regional comparison](interface-results.md) found 23 positive panel assignment gaps among 30 graph gains. In exploratory inspection the same-side front and back sleeve pieces often exchanged partners, and their generated separation exceeded the typical reference separation. Freeze the following development comparison before generating any revised coordinates. Preserve all previous scores.

## Anonymous pair models

Use the same 10,000 training geometries and Vertical's 500 image-conditioned drawings at seed 1212. Consider distinct panels joined by two or more stitches. In serialization order, form the key from the two cyclic occupancy masks (including free edges) and the sorted list of crossing indices, order bits and flips. Keep the original first vertex and the panel order, which may encode drafting conventions. Neither group keys nor inference read a category, body region or panel name as a feature. Collect every occurrence. Only fit groups with at least 64 observations. If candidates share a panel, take more shared stitches first, then more observations, then earlier panel indices. No panel participates twice.

Center each ring on its own vertex mean in mm. Concatenate the two ordered rings as one vector. Estimate the population mean m and covariance C. A principal direction u gives a linear constraint on vertex coordinates with target uᵀm and variance uᵀCu plus 9 square mm. Use the same 3 mm and 10 mm modeling scales as the [single-panel study](contour-covariance.md). With observation y solve the quadratic problem with data term ||x−y||²/100 and prior term (x−m)ᵀ(C+9I)⁻¹(x−m). Restore both centers. Save the private learned parameters and per-image pair references.

* Original retains the sealed Vertical drawing and its solve.
* Separate uses exactly these training groups, means and diagonal covariance blocks, zeroing both cross-panel blocks.
* Paired keeps both cross-panel blocks.

Each revised arm applies the same differential two-step seam closure as the [chord intervention](panel-chord-execution.md). Add close(revised) − close(original) to the original. Clip the whole design's proposed correction by one common factor for a peak vertex L1 distance of at most 10 mm. Keep predicted curve controls, placement, partners and Separate's emitted requests fixed. Apply the same final bounded solver to each new drawing with its own 10 mm limit. Report each displacement separately. Do not claim a 10 mm end-to-end limit. Unchanged inputs reuse Original. Count every rejection and failure.

## Decisions

Check the training path on 128 designs before fitting all. Seal the 16 standard pilot predictions and reproduce them in the 500. Keep references out of the inference process. Grade after prediction using the independent regional correspondence, verification and joint tests, without changing sampling or costs. Replay the pilot against the original grade. Report all 500, the 111 unseen contours and 42 new graphs, the prior 23 conflicts, and all affected designs. Count gained and lost assignments, repairs, harms, T1 failures, IoU and stitch F1. Include paired design and contour-group 95% intervals (10,000 replicates, seed 1212). Diagnose the sleeve observations separately from adoption.

Adopt Paired only with strictly more complete and verified drawings than both controls, positive lower design and contour-group bounds for verification versus Original, no fewer joint successes, no more cutting failures and mean IoU and F1 losses at most .005 versus either. Require at least one verified new multigraph to claim transfer there. An increase in matches without an increase in verification calls for tracing the recovered pairs under the actual predicted instructions. This analysis uses previously inspected development designs and leaves E1 untouched.
