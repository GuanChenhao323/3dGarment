# Can replacing a few panel drawings restore the intended assignment?

[Size and shape intervention](witness-dimensions.md). Thirty of the 42 novel cases missed the correspondence on all three of predicted geometry, corrected size and corrected normalized shape. All 37 initial misses had a panel-assignment conflict. A large number of swapped panels could still reflect a single disruptive outline. Test the scope of a coordinate intervention before designing a training loss.

Keep the same 42 pairs, exact supplied structure and independent matcher. The only allowed intervention is to replace a generated outline by the corresponding decoded reference outline at its original stream address. Use the Predicted and Declared drawings. Both have access to the exact plan. Only Declared used target relations before closure. Both use target outlines in this diagnostic. No generation, drawing model or benchmark is changed.

## Minimum number of replacements

Index rows and columns by the intended correspondence. Let C be the original centered Chamfer cost matrix. Let D contain target-to-target costs. Binary variable b_i selects which row to use. For A_i = C_i + b_i (D_i − C_i), minimize the sum of b subject to

    v_j − v_i ≤ A_ij − A_ii  for every i,j.

Necessity follows from assignment duality. If the identity is optimal, a dual optimum is tight along the diagonal, so its row variables equal A_ii − v_i. Conversely any feasible v and those row variables attain the diagonal total in the dual. Fix v_0 at zero. Include ties without changing the actual evaluator. Solve once for panels only. Then require every incident sewn edge index to return its intended partner address **inside its intended panel** under the fixed edge matcher. Force replacement for any panel failing that test. Check the exact solution against a fresh Hungarian optimum, and compare against exhaustive choice on synthetic small matrices. A target copy must match its own sewn edges.

This is a minimum for the specified identity and allowed full-outline substitutions. Another branch of a symmetric plan could also suffice for stitch matching. Continuous contour edits, a different mapping or matched stitches with different edge indices can require fewer changes. Do not interpret this count as a lower bound on arbitrary repairs. Rerun the original matcher with its actual ordering on the selected drawing, retain tie failures and separately count cut failures and residuals on the supplied addresses.

## Selection controls and decision

At the same oracle number of panels as the joint panel and edge solution, substitute the largest individual assigned-to-target Chamfer errors or the largest predicted excesses above 3 mm summed by incident panel. Count a dart once per incident panel. Rank ties by generated order. Repeat the latter with exactly two panels on every incomplete design, leaving complete designs intact. All use reference outlines, and the budget and completeness test also use the reference. No control is autonomous.

On the 37 initially incomplete novel Predicted designs, if at least half recover complete matching with at most two substitutions under the panel and edge solution, prioritize local shape corrections. Otherwise prefer supervision of the assignment over the whole garment. If the excess-based selection captures fewer than half the successful repairs at matched budget, avoid using seam residuals alone as the localization signal. Report the matched familiar group and Declared results regardless. First run two pairs, then all 42 with pilot replay.
