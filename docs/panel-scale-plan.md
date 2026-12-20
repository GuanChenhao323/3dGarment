# Planning panel size before projection

Development follow-up to [the two repeated fits](assignment-repeat-results.md).
Freeze Combined drawings ec79d3b6 and both predicted programs on each of the
111 unfamiliar contours, including the 110 other than the motivating case and
the 42 unfamiliar multigraphs. No new training. No reference or grade input
to size selection. Preserve the previous Reserve arm and all failures.

For each generated contour permit one scale about its vertex mean in
[0.9, 1.1]. Bound the L1 motion of vertices and curve supports by 10 mm
per panel. Keep placements, normalized curves, stitches and commands.
The unchanged Reserve projection may then move up to 10 mm. Thus the
new pair has a 20 mm triangle bound from Combined. A benefit over
unchanged Combined alone cannot establish an effect at equal budget.

Apply the same screen to both new arms. Leave existing Reserve-feasible
drawings untouched. On the rest, allow a latent local move in the Reserve
linear model with 9.99 mm peak and 0.01 mm extra tolerance margin inward.
Keep the original if this program has no feasible scale. This screen uses
only emitted commands. Discard latent vertex moves before actual projection.

* Lookahead minimizes summed panel movement bounds subject to that screen.
* Immediate minimizes summed positive seam violations before local movement,
  without the latent constraints. Use the same scale limits and cap the
  summed movement by Lookahead's optimum plus numerical tolerance.
  The gate is shared so this comparison tests scale selection conditional
  on the existence of a solution. It cannot test unconditional resizing.

Reparse and check length scaling, cut failures and the original projection
on each proposal. Count rejections and keep the baseline for unsafe scaling.
Grade via the previous independent matcher and solver suite, including
equality and modal rules on each common start. Any incomplete initial
match still earns zero verified and joint. Archive changes separately and
reuse sealed grades for unchanged outputs. Report match, program, fidelity,
projection and joint transitions, fit-specific and deduplicated results.

Continue this branch only if Lookahead gains at least one distinct joint
design over both controls outside the motivating input, with no joint
loss or drop in complete count in either fit and at most .005 reduction
in each mean initial IoU and F1 relative to unchanged. Passing would
warrant a further test, since the six correct starts were already diagnosed.
Otherwise localize the failure and prioritize the upstream bottleneck.
