# Does a recovered ease allowance support an edit?

A pair of equal-length curves can satisfy many different ease caps. To expose those differences, ask the drawing to use the full permitted allowance. This is a numerical stress test on generated sewing lines. Real cutting, fabric response and fit require separate tests.

## Development plan before editing

Use all 388 Geometry adapter outputs from [the amount study](draft-edge-transfer.md). Freeze the Mixed projected drawing as a common parent. No second edit budget enters the original T2 comparison. In canonical unordered stitch address order, choose the first stitch called ease by **any** of Reader, Mixed or Procedure. This choice uses no reference information. Record missing or invalid parents and missing targets. Reader includes the lookup fallback on unsupported names.

For a predicted ease cap c, temporarily impose donor length D = (1+c) R, with R the receiver length. Keep all other instructions from the common parent. The solver's existing ratio equation implements this point constraint. The persistent seam stays ease, including in DXF export. A policy that has no ease at that address abstains. Repeat uses the original unmodified parent instructions in the same solver. Retain an unmoved parent control. All solves have a new 10 mm L1 budget per vertex from the same parent. Preserve all outcomes including inability to reach a requested ratio.

Primary comparison on the shared set of selected addresses independently matched to reference ease is Mixed versus Reader for reaching the reference upper boundary within 3 mm in receiver units, with the correct predicted donor. Compare Procedure separately. For Parent and Repeat score actual lengths without requiring an emitted direction. Check how often a policy reaches its own target and misses the independent one. Count newly broken and repaired nontarget matched seams at fixed addresses. Whole-design success additionally requires complete initial correspondence, a clean cutting check and compliance of all other pairs. Report selection and coverage on all 388. This is a conditional edit diagnostic. It does not replace the independent post-solve rematching trial.

For downstream tracing, follow every Geometry case where Mixed alone beats at least one of the fallback reader and procedure table in *full instruction recovery* before execution. These nine cases are selected retrospectively. Trace parent, repeat and all applicable edits through DXF readback and 25 mm mesh sampling. For CPU XPBD, take the first case by original rank in each of three disjoint groups (gain over Reader only, over Procedure only and over both). Keep missing or failed outputs. Compare parent, Mixed edit and corresponding reference using the same assembly setup. The mesh comes directly from the pattern. DXF readback is a separate check.

## Results on the fixed common parent

Out of 388 designs, 19 generations failed, 178 had no predicted ease in any policy, and 191 supplied a target. Only 93 selected stitches matched a reference pair. In 56 the reference specified ease, including 33 designs with complete correspondence. Forty of the 56 original lengths already met the reference upper boundary. We therefore also report the 16 that needed a change.

| Policy | Reached / 56 | Reached from outside / 16 | Whole / 56 | Whole from outside / 16 |
|---|---:|---:|---:|---:|
| Unmoved parent | 40 | 0 | 14 | 0 |
| Repeat | 39 | 0 | 16 | 0 |
| Reader | 40 | 3 | 15 | 1 |
| Mixed | 44 | 4 | 17 | 1 |
| Procedure | 45 | 5 | 18 | 2 |

Mixed gained four targets and lost none against Reader (paired exact p = .125), but gained only one of the 16 initially outside tolerance relative to Reader. It lost one target to Procedure without a gain. Eight Mixed edits satisfied their own point request while missing the independent upper boundary or its direction. Of the 56, one had no Mixed ease at the selected address. On the other seams, Mixed repaired ten and broke two in these designs. None of these counts establish improved general editing ability. Target choice is symmetric across predicted labels, but the parent was projected under Mixed.

[Counts](../reports/draft_ease_scores.csv) · [Paired changes](../reports/draft_ease_pairs.csv)

## Export on nine full-recovery gains

Six drawings gained against Reader only, two against Procedure only and one against both. The first union target was a reference ease on six. Reader and Mixed each abstained on three, leaving 39 available outputs across the five policies. All passed the DXF and mesh structure checks. Direct DXF layer readback and the 25 mm rest mesh introduced zero new 3 mm violations and removed zero. This preserves errors as well as successes. For example, the six Mixed edits contained four ordinary seam violations in total on the original correspondence at all three stages. Five met the independent upper boundary and all other seam tolerances, the same count as Repeat. The nine cases were selected on improved label recovery, so these are conditional results.

[Curves, exported sewing lines and rest mesh](../reports/draft_ease_export_scores.csv)

## Reproduction

Use the [draft transfer roots](draft-edge-transfer.md). Keep all DXF files and numerical trajectories under the server's private run directory.

```bash
twice() {
    python "$@" --first
    python "$@"
}
twice scripts/activate_draft_ease.py "$validation" "$head"
twice scripts/score_activated_ease.py "$validation" "$refs" "$lookup" "$head"
twice scripts/trace_draft_ease.py "$validation" "$refs" "$lookup" "$head"
twice scripts/trace_draft_ease.py "$validation" "$refs" "$lookup" "$head" --xpbd
```

## Why did only four of sixteen edits reach the requested boundary?

A [privileged diagnosis](../reports/draft_ease_limit_scores.csv) reuses the 16 parents outside tolerance. Each intervention is solved from the same parent. The first two cases by rank were replayed before the full diagnostic. These estimates use scoring information and cannot be offered as model results.

| Information supplied to the solver | Target reached / 16 | Whole design / 16 |
|---|---:|---:|
| Original Mixed predictions | 4 | 1 |
| Reference cap when type and side are correct | 8 | 2 |
| Reference type, donor and cap at the edited seam | 11 | 4 |
| Reference instructions at every matched seam | 11 | 7 |

Correct amounts recovered four additional targets. Correcting the target role and side recovered three more. Even the correct target equation left five misses. Replacing all matched requests fixed one of these and lost one previously reached target. The last comparison also repaired 20 nontarget violations without adding any. The evidence implicates both prediction errors and the interaction of the edit with nearby constraints under this solver and motion budget. It does not prove geometric infeasibility.

Run `twice scripts/diagnose_ease_limits.py "$validation" "$refs" "$lookup" "$head"` after edit scoring.

## Assembly on three selected examples

We ran the CPU Warp backend with the default cotton settings, 25 mm mesh spacing, generated or reference placement, a procedural body and a 240-frame cap. The mesh replay checked rest coordinates, faces, placement, panel membership and the last trajectory frame. Two of three selected addresses had no Mixed ease request. Only one edited trial could run. There were three parents, one edit and three references. None converged. All four generated trials and two references dropped more than one metre on average across vertices. Two parents, the edited trial and two references had nonadjacent triangle intersections at the final frame. The seven runs therefore provide no evidence of improved three-dimensional fit. The failed reference controls require an assembly investigation before interpreting differences between policies.

[Assembly counts](../reports/draft_ease_xpbd_scores.csv) keep the three selected cases in each row. The displacement, strain and mean seam gap columns sum per-run statistics over simulated cases. The absent edits contribute no measurements.

## Can the same edit fit the displacement budget?

We replayed all 16 out-of-tolerance targets. The same edit parent, frozen correspondence and 3 mm check apply in every column. Single uses the original solver. The CSV field suffix `repeat` in this diagnostic denotes iterative solving with the edit active. The earlier no-edit control is separate. Iterative relinearizes the violated seams after each accepted step, up to six steps. Each vertex has a total of 10 mm of L1 travel across all steps. We subtract the path already traveled, including motion that was later reversed. Each step protects previously satisfied requests. Ring also exposes the other endpoints of requests touching an active vertex. Isolated removes all requests except the target during the solve. The evaluator still checks every matched seam.

| Supplied instructions | Single | Iterative | Ring | Isolated |
|---|---:|---:|---:|---:|
| Mixed | 4 / 1 | 4 / 1 | 4 / 1 | 5 / 0 |
| Correct target | 11 / 4 | 12 / 4 | 11 / 4 | 14 / 3 |
| All matched corrected | 11 / 7 | 13 / 8 | 12 / 8 | 14 / 3 |

Each cell reports target hits / whole designs out of 16. Only the first row uses model information throughout. The [paired results](../reports/draft_ease_reach_scores.csv) include one Mixed abstention. A whole pass requires all addresses matched, the target attained on the correct side, no other directed error and valid cuts.

Two of the five single-step misses with a correct target are beyond reach under this endpoint budget. They are excluded even if other seams are dropped. Isolating the target reaches the other three but introduces eight errors on other seams over the 16 designs. The extra ring has no target advantage over repeating the original active set. We carry Iterative forward to both free generators as a development ablation.

### Bound and scope

For each straight or Bézier edge we bound the evaluator's length with control points fixed. Its quadrature is a positive weighted sum of norms of affine derivatives, hence convex in the endpoints. The tangent at the original endpoints gives a lower bound. For each movable endpoint subtract 10 times the infinity norm of its gradient from the original length. Clip the result at zero. An upper bound follows by evaluating every pair of extreme points of the endpoint displacement diamonds. Endpoints incident to circular arcs stay fixed. Treating shared endpoints independently relaxes the problem.

Let the resulting intervals be [a, A] and [b, B]. For a gather ratio r, the residual is at least max(0, a/r − B, b − A/r). For ordinary equality set r to one. For a directed ease allowance e, use max(0, a/(1+e) − B, b − A). Activating its upper limit instead uses the ratio equation with r = 1+e. We exclude a request only when the bound exceeds 3.00001 mm. A smaller bound leaves feasibility open. These bounds concern the implementation's curve lengths, frozen controls, pairing and arc restrictions.

[Bartol et al., Section 3.2](https://arxiv.org/html/2606.29419v1) optimize anisotropic body-relative material allowance and couple corresponding seam segments with length and shape terms. In this experiment the edited variable is a directed allowance between two generated edges. The isolated control tests the cost of ignoring their neighboring requests.

Run `twice scripts/probe_ease_reach.py "$validation" "$refs" "$lookup" "$head"` after the earlier diagnosis.
