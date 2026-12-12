# Joint closure and seam lengths on generated contours

The input is the original masked serial program prediction from a single development image. It supplies every panel, edge, stitch and flip. The same drawing is decoded with equality, predicted operations from measured supervision, predicted operations from program supervision, and the independent reference operations on the matched subset. Only the last condition uses reference data for solving. Incomplete matches can leave that condition with fewer constraints. The other three always use all predicted stitches.

This is an experiment in constrained decoding after an image model. It does not retrain the action model. It cannot repair the count, order or incidence of predicted seams. Results apply to the 500 development inputs only.

## Variables and geometry

For edge $i$ from vertex $s$ to $t$, let $P_i(u)$ be the original millimetre curve, $L_i$ its length and $d_i=x_t-x_s$ its chord. Assign one displacement $v_s$ to each panel vertex. The optimization also gives each edge a signed change in raw length $h_i$. Decode a point by

$$
 P_i'(u) = P_i(u)+v_s+\frac{h_i}{L_i}\big(P_i(u)-x_s\big).
$$

Require $v_t-v_s=(h_i/L_i)d_i$. Thus each transformed endpoint agrees with its neighbour. Summing the endpoint equations around a panel gives a closed contour. Positive scaling preserves the shape of each normalized curve, including its chord direction. The transformed length is $L_i+h_i$, exactly linear in the unknown. B茅zier handles transform with the same scale. A circular arc retains its side and major/minor branch while its radius scales. Near-zero lengths and diameter-clamped arcs are translation-only. The implementation checks the materialized lengths and endpoint equations numerically. Incident unit tangent directions are preserved wherever the original tangents are nonzero.

Let $z=L_b+h_b$ denote the finished length on the receiving edge. Eliminate it by substitution. For plain and gathered seams require $z$ near $L_a+h_a$ and $(L_a+h_a)/r$, respectively. For allowable ease $e$, require $z$ near the interval $[(L_a+h_a)/(1+e), L_a+h_a]$. In each case the distance to the point or interval is the directed error in millimetres. Endpoint order matters for the last two operations. A nonnegative slack per seam pays only for error beyond 2.99 mm. A seam already within the 3 mm check cannot increase its excess. Minimize the sum of slacks plus $0.02\sum_s\|v_s\|_1$. This is a soft coupling with an independent 3 mm acceptance test. The physical raw lengths can still disagree with a rule.

## Whole-curve motion

The endpoint budget is 10 mm in L1. For a linear segment this covers every intermediate point by convexity. For a curve impose the same budget on the point displacement using $\|(x,y)\|_1=\max(|x+y|,|x-y|)$. Only the two extreme values of each diagonal projection of $P_i(u)-x_s$ are needed. Bound B茅zier extrema conservatively by the control hull. For an arc take its endpoints and all radial diagonal directions belonging to its sweep. With the extrema fixed, the four absolute-value constraints become linear inequalities. No motion is certified outside the chosen curve family.

The lower bound on the new length is the smaller of the original length and the larger of 5% of that length and 1.00001 mm. Try the full solution followed by halves down to one eighth. All fractions preserve the linear closure constraints. Reject new degeneracies, new T1 failures, any new violation of a previously met proposed rule or failure to reduce total excess. Otherwise retain the original contour. Recheck all proposed and transferred relations on the decoded curves.

The [previous solver](../scripts/solve_local_seam_graph.py) fixes interior control points and locks arc endpoints. It linearizes other edge lengths about the input vertices. Both solvers enforce a 10 mm vertex budget. The new method changes the movement family and its cut guard, so their end-to-end difference alone cannot isolate the cause of an improvement. Compare operation sources within a solver to assess the effect of predicted relations.

## Evaluation and failure analysis

A match is determined on the generated drawing before solving. Retain it when counting repairs and new errors, and grade T2 with the independent reference transfer. Unmatched predicted stitches receive the evaluator's equality default and at least one match is required. Strict T2 additionally needs a full match. Rematch the final drawing to compute panel IoU, Chamfer distance, stitch F1 and stable directed success with no T1 failure. Verified success is the intersection of that stable test with T2. Overall means of IoU and F1 include failed generations with zero credit. Chamfer is averaged over valid drawings only. Paired confidence intervals use 10,000 resamples of designs. Keep all 500 designs and the same 111 unseen graphs as in the [serial study](anonymous-pattern-study.md).

On any transferred violation, first check the predicted operation on the same pair. Count an unmet prediction as unresolved, even when the predicted operation differs from the reference. Within that category tabulate how many would pass when using the reference-only plan. A satisfied prediction that fails reference grading can have the wrong operation type, the wrong long side or a different amount. In the last group, freeze the receiver and replace the other length algebraically by the nearest length that exactly meets the predicted rule. Count a margin case if this suffices under reference grading. This scalar diagnostic says nothing about the feasibility of moving the adjoining edges. The complete subset uses drawings with full initial matches. The all subset retains failed designs.

## Reproduction

Use the frozen serial outputs and environment from the [anonymous study](anonymous-pattern-study.md). Each stage checks input hashes and retains per-design evidence only in the research account. The first eight cases exercise all three interfaces. Their sealed records are reused when scoring the 500 designs.

```bash
d="$OUT/anonymous/full"
s="$d/shared_length"
for flag in --first ""; do
  python -B scripts/solve_shared_lengths.py "$d/pred" "$d/score" "$s/solve" $flag
  python -B scripts/diagnose_shared_lengths.py "$d/pred" "$d/score" "$s/solve" "$s/errors" $flag
  python -B scripts/score_shared_lengths.py "$PAIR" "$REF" "$d/pred" "$d/score" "$s/solve" "$s/rematch" $flag
done
```

[PatternGSL](https://arxiv.org/html/2606.24564v1) describes relative curve parameters and explicitly indexed stitches. Here the shared quantity is the length after accounting for the sewing operation. We test whether that quantity can couple the changes to all edges around a closed boundary. The image model still has to predict the operation and the incident edges.

## How much movement is necessary?

Only the original drawings with complete independent stitch assignments enter this reference diagnostic. The all-input count is preserved alongside the conditional count. We use three nested tests at 10 mm.

1. Allow each chord to turn and change length within the L1 endpoint budget. Scale its arc length in proportion to chord length and ignore the rest of the curve for the movement bound. Reject a seam only when the resulting two intervals cannot overlap under the reference relation and tolerance.
2. Restore fixed directions and the complete movement constraints, but let edges translate independently. In diagonal coordinates, the maximum allowed fractional length change times the larger diagonal span must be at most twice the budget. A common translation can centre the two intervals independently. Apply the implementation's positive length floors and fixed-arc cases as well.
3. Restore the cyclic panel constraints. Minimize a single maximum displacement with the reference residual constraints imposed at 3 mm, independent of the soft decoder. Use one origin translation per panel and integrate successive edge changes around the boundary. Each sum of changes around a panel must vanish. Check each finite optimum by reconstructing its curves. No T1 checks enter the optimum, and isolated feasibility does not imply a joint solution.

Two isolated equal-length requirements on opposite edges of a 100 mm wide rectangle, matched to widths 130 and 70 mm on two other rectangles, illustrate the distinction. Each match can meet a 3 mm tolerance using 6.75 mm per vertex in isolation. With fixed directions the opposite lengths coincide, and the two other rectangles must each change width by at least 27 mm at the minimax solution. The required radius becomes 13.5 mm.

```bash
for flag in --first ""; do
  python -B scripts/minimum_seam_radius.py "$d/pred" "$d/score" "$s/solve" "$s/radius" $flag
done
```

## Checks and controls

Use the original control model and reference files from the same development split. The [fixed summary](../reports/shared_lengths_fixed_500.csv) measures errors at the original addresses. The [error analysis](../reports/shared_lengths_errors_500.csv) splits violations by whether they satisfy the proposed rule. The [radius table](../reports/shared_lengths_radius_500.csv) reports diagnostic feasibility under the reference operations.

The [success check](../reports/shared_lengths_verified_500.csv) starts from all 500 outputs. Stable success implies complete original correspondence, directed success and no cutting failure. Check that gate on each input. For every eligible output, rebuild the curves, re-evaluate reference errors and T2, and independently rematch stitches. All other outputs receive zero success. This is sufficient for a stable success count. The separate full replay is needed to assess T2 without the gate, lost correspondences and fidelity on all valid drawings. The non-equal and gather counts are nested subsets of verified successes by reference operation, with the same overall denominator.

Run the [plain control](vertex-reachability.md) before the second loop. Its original image decoder never trained against either operation source. Crossed predictions additionally use the frozen measured and program models. Only its equality projection provides a no-relation-supervision comparison to joint generation with this solver.

```bash
for flag in --first ""; do
  python -B scripts/check_shared_success.py "$PAIR" "$REF" "$d/pred" "$d/score" "$s/solve" "$s/check" $flag
done
for flag in --first ""; do
  for mode in solve stable score; do
    python -B scripts/plain_shared_lengths.py "$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred" "$d/plain_score" "$s/plain" "$mode" $flag
  done
done
```

## Paired generation and boundary controls

The [program-generator replay](../reports/shared_lengths_summary_500.csv) reports full rematching. The [paired generation control](../reports/paired_lengths_summary_500.csv) compares the two generators on the same input ranks. Check the fast gate against full rematching per design, including failures, before interpreting differences. A [single-backbone readout](pair-readout.md) tests whether the plain decoder's own edge states support directed prediction.

In the boundary variant, allow an unstitched straight edge to rotate. Require the new chord's projection onto its old unit direction to exceed or equal the original domain's lower bound. This preserves a positive length bound and keeps the program linear. Shared vertex displacements still close each panel. Stitched edges and curves preserve their original directions. Keep the 10 mm displacement limit and the independent 3 mm evaluation. The tight variants change the soft target from 2.99 to 0 mm on non-equal operations only. The fixed rerun controls for changes in the linear program implementation, including ties.

On the [147 complete matches](../reports/free_boundary_radius_500.csv), 134 have eligible straight boundaries. With reference operations the hard feasibility count at 10 mm rises from 52 to 62. All ten newly feasible drawings have exact graph agreement. This calculation precedes cut checks and rematching.

```bash
for stage in stable program both; do
  for flag in --first ""; do
    python -B scripts/compare_shared_generators.py "$d/score" "$s/solve" "$s/check" "$s/rematch" "$d/plain_score" "$s/plain" "$s/paired" "$stage" $flag
  done
done
for flag in --first ""; do
  python -B scripts/probe_free_boundary.py "$d/pred" "$d/score" "$s/solve" "$s/radius" "$s/free" $flag
  for mode in "" --full; do
    python -B scripts/run_free_boundary.py "$PAIR" "$REF" "$d/pred" "$d/score" "$s/solve" "$s/check" "$s/variants" $flag $mode
  done
done
```

The [first verification pass](../reports/free_boundary_verified_summary_500.csv) counted 43 successes in both fixed implementations, 45 with rotation and 51 with rotation and the tighter non-equal target. Tightening alone gave 41. In the [paired comparison](../reports/free_boundary_verified_contrasts_500.csv), tightening with rotation added six successes and lost none. No condition verified an unseen graph. Full rematching is required to assess fidelity across all inputs.

The [full rematch](../reports/free_boundary_full_summary_500.csv) on the joint generator yielded 79 T2 passes for the tightened free-boundary arm. Only 53 were complete matches and 51 survived stable verification. [Tightening relative to the same rotating-boundary solver](../reports/free_boundary_full_contrasts_500.csv) added six T2 passes while both fidelity difference intervals included zero. The fixed rerun and the archived implementation agreed on verified success per design, but differed on reassignment counts (302 and 307). Keep them separate for fidelity comparisons.

To reproduce the [precision check](../reports/fixed_rematch_precision_500.csv), compare the two archived fixed-direction solutions. Rebuild both geometries. Recompute panel assignments and reproduce the stored IoU and F1 for every F1 disagreement. This audit does not change the original metrics.

```bash
python -B scripts/audit_fixed_rematch.py "$PAIR" "$REF" "$d/pred" "$d/score" "$s/solve" "$s/rematch" "$s/paired" "$s/variants" "$s/precision"
```
