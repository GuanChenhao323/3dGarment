# How much can one calibration curve recover?

On 500 Geometry drawings the Shape reader had the right sewing order, operation and donor on 139 designs. The best possible shared nondecreasing function of the generated donor-to-receiver arc ratio could recover at most **90** whole programs. Even an evaluator choosing the function after seeing all labels could preserve only **86 of the 87** original Contour successes. The best shared function of the unclipped Shape score could reach 94, also losing at least one original success.

These are finite-sample bounds under fixed choices, not predictions on new images. We use the same development inputs, 26 rejected drawings and [single-correspondence checker](ordered-drawings-results.md) as the [panel shape study](cycle-shape-results.md). A program must pass on all its stitches under one correspondence. We ignore unsewn positions unless full boundary matching is explicitly stated. No result here is a geometric solve or a T2 score.

![An invented order conflict and the measured finite-sample bounds](../paper/monotone_gathers.svg)

## Why investigate order?

A gather requests that the longer edge supply material at multiplier t. Two things can go wrong when the model reads that number from a generated design. The arcs can have the wrong lengths. The estimator can also put too much weight on frequent training values even when the lengths are informative. To isolate these effects, we [substituted arcs](cycle-arc-inputs.md) in Contour's training-example weights without changing the predicted roles, pools, candidate amounts or reference checks. We also tested the closest training multiplier to the measured length ratio. Ease retained its corresponding Contour estimate because it denotes an upper bound.

| Shape, 500 inputs | At least one correspondence | All compatible correspondences |
|---|---:|---:|
| Contour on generated arcs | 87 | 85 |
| Supply reference donor arc | 91 | 87 |
| Supply reference receiver arc | 87 | 85 |
| Supply both reference arcs | 93 | 89 |
| Nearest multiplier from generated ratio | 84 | 84 |
| Nearest multiplier from supplied ratio | 114 | 110 |
| Choose from the address pool using target declarations | 124 | 117 |

Only the first and fifth rows use generated measurements alone. We mapped each reference length to the predicted endpoint under the same correspondence used for verification. A component alignment can pass locally yet be impossible to complete. To test the universal condition, we maximized the number of failed components over perfect assignments using only role-preserving edges. We also minimized that number to test existence. In the [any-correspondence comparison](../reports/arc_inputs.csv), supplying both lengths to Contour rescued six of 37 recoverable failures, versus 27 for the nearest supplied ratio. The [paired differences](../reports/arc_effects.csv) have 95% percentile intervals of 2 to 11 and 18 to 38 designs respectively (10,000 image resamples, seed 1212). Reference arcs encode much of the drafting decision by construction.

**A test without reference arcs.** We [weighted training intervals](cycle-residuals.md) by the implied receiver residual e = D/t − R in millimetres, where D and R come from the generated drawing and t from each training observation. The primary rule multiplies Contour weights by 1/(1 + (e/3)²). It recovered 84 complete programs, losing three with no gains over Contour (−7 to 0). All three losses were on nonmodal designs, defined by a reference gather differing from 1.1 by more than 0.000001. The 10 mm version reached 86. A 3 mm Gaussian and a heavy tail without Contour weights each reached 84. [All counts](../reports/resweight_scores.csv) retain the original generation failures. The [paired comparisons](../reports/resweight_pairs.csv) missed the [advance rule](../reports/resweight_gate.csv). We did not replace the solver input.

## A finite-sample bound with a witness

Consider one compatible pairing of a generated gather with its reference. Let x be any scalar predicted at that stitch, L the reference receiver length and t the reference multiplier. The independent test permits a prediction p when L |p − t| / t ≤ 3 mm. At positive L the exact feasible interval is

**I = [max(1.1, t − 3t/L), t + 3t/L].**

Zero L adds no restriction. We represent stored finite numbers by exact rationals and use the decimal floor 11/10. For the ratio input, zero generated receiver length sorts after every finite input. The same x must receive the same output.

**Criterion.** A nondecreasing map f can satisfy all chosen intervals if and only if for every pair with xᵢ ≤ xⱼ the lower limit of Iᵢ is at most the upper limit of Iⱼ. Necessity follows from the order of the predictions. For sufficiency, set f(x) to the maximum lower limit over all observations with score at most x, including every tie. This meets every upper limit by the pairwise inequality. Extend the map as a step function, starting at 1.1.

**Whole garments.** A cyclic successor and a seam partner determine the rest of a connected component once a root is mapped. We enumerate compatible roots, preserving all flips, operations and donors. We combine components bijectively and collapse identical directed assignments. Shape yielded 164 assignments across 139 role-correct designs. We reject any assignment with an incorrect fixed ease or internally inconsistent intervals. Each remaining assignment is a vertex. Join vertices from distinct designs when their combined intervals satisfy the criterion. A clique gives at most one assignment per design. By the pairwise criterion, its entire union admits one common function. Conversely, all successes of any such function give a clique. Its maximum size is therefore the exact finite-sample ceiling for this class.

We reconstruct a curve and verify every interval for a maximum clique. A second branch-and-bound search checks that no larger clique exists. It partitions remaining vertices into independent sets and bounds any extension by summing the largest remaining weight in each set. Giving each original success a bonus larger than the cohort size maximizes retention first, then the number of designs. This is a separate optimization. [Assignment enumeration](../scripts/enumerate_gather_witnesses.py), [exact bounds](../scripts/bound_monotone_gathers.py) and [small exhaustive tests](../tests/test_monotone_gathers.py) are available. The server retains the witnesses and knots.

## What can the score order express?

The [registered ratio study](monotone-gathers.md) allows arbitrary output values, including values absent from training. Under fixed Contour ease, 132 Shape designs remain eligible. One shared curve of generated ratio reaches 90. Allowing a different curve for every design reaches 120, including 34 failures of the original estimator. With reference arcs those bounds both reach 131. With perfect ease too, the corresponding [bounds](../reports/monotone_gathers.csv) are 96 and 127 on generated ratios, 138 and 138 on supplied ratios. Procedure with its own fixed roles and ease reaches 91 and 106 on generated ratios. It can keep all 87 original successes and add at most three.

We [replayed the frozen networks](gather-context-scores.md) at all 2,037 predicted Shape gathers, always reading the same donor even if another classifier would choose a different operation. The order test uses pre-clamp scores. Dark receives no image and Shift rotates the image by 250 positions. Raw uses the decoded log score with the original clamps, the measured ratio with a 1.1 floor or the constant 1.1. Ease stays at Contour across this table. Thus Raw for Shape is a hybrid and differs from using the network's own ease amounts.

| Scalar input | Raw / 500 | Shared ceiling / 500 | Per-design ceiling / 500 | Shared / 303 nonmodal | Per-design / 303 |
|---|---:|---:|---:|---:|---:|
| Constant | 84 | 84 | 93 | 3 | 9 |
| Measured ratio | 84 | 90 | 120 | 6 | 36 |
| Graph | 84 | 90 | 102 | 6 | 18 |
| Shape | 81 | 94 | 120 | 10 | 36 |
| Metric | 80 | 91 | 121 | 8 | 37 |
| Dark | 84 | 90 | 103 | 6 | 19 |
| Shift | 79 | 88 | 115 | 7 | 31 |

The [subset maxima](../reports/context_limits.csv) are optimized separately. None meets the advance rule. This result limits scalar recalibration with a fixed ordering. It places no upper bound on a predictor that uses multiple inputs to change the ordering, predicts new roles or changes the drawing.

## How many values does a garment need?

The [default experiment](default-gather.md) gives every stitch a choice of 1.1 or an additional shared value, with the evaluator choosing both the switches and the value. After removing intervals containing 1.1, choose the smallest remaining upper endpoint and remove every interval containing it. Repeat. The intervals that force new points are pairwise disjoint, proving that fewer points cannot suffice. We also explicitly checked all candidate upper endpoints for the single-extra-value test.

Of 303 nonmodal designs, 49 had a complete directed assignment and 48 retained acceptable fixed ease. Among these 48, the [minimum number of additional multipliers](../reports/defaults_levels.csv) was one on 13 designs, two on 32, three on two and four on one. Thus only 13 designs were expressible with one additional amount. A [single threshold](../reports/defaults_switches.csv) on the Shape score could select the right stitches on all 13 given favorable values. The no-image model could do so too. This test provides no evidence for an image advantage.

We next [required shared values within groups](gather-scalar-groups.md) computed on the generated drawing. A group can use the default only if every member admits it. Otherwise a common assignment requires a nonempty intersection of their allowed intervals. The same interval cover gives the number of further values the garment needs. Counts below are conditional on the 48, with one compatible correspondence per garment. Their 252 gather stitches include both default and nondefault requests.

| Which stitches must agree? | Groups | Designs feasible | Feasible with at most two values beyond 1.1 |
|---|---:|---:|---:|
| Entire garment | 48 | 9 | 9 |
| Connected by gathers | 88 | 37 | 37 |
| Same donor panel | 138 | 45 | 44 |
| Same receiver panel | 138 | 41 | 39 |
| Same directed pair of panels | 176 | 48 | 45 |
| Separate stitches | 252 | 48 | 45 |

The [directed pair](../reports/gathertie_coverage.csv) was the coarsest tested grouping preserving both counts. It removed 76 of 252 scalar slots (30.2%). An [earlier training study](interface-gather-results.md) also found identical declared multipliers across repeated contacts for a given directed pair. The present check uses generated Shape roles and tolerances on Geometry drawings. It does not prove equality of source variables during edits. A useful next comparison is whether pooling both panels' observations improves the actual amounts on the same image inputs. Neither the bound nor the compression count demonstrates improved execution.

## Reproduction

Start with the [archived shape and scalar comparison](cycle-shape-results.md#reproduction), its shell environment and the same private development directories. Use its definitions of `twice`, `val`, `addr`, `refs`, `out`, `star`, `args`, `paired` and `py`. The optimization used NetworkX 3.4.2. For a clean reproduction with those prerequisites, run the stages below, pilot then all. The scripts keep individual scores, maps and optimal witnesses on the server.

```bash
twice scripts/diagnose_cycle_arcs.py "$val" "$addr" "$refs" "$out" "$star"
twice scripts/predict_cycle_residuals.py "$val" "$out" "$star"
twice scripts/grade_cycle_residuals.py "$val" "$addr" "$refs" "$star"
twice scripts/enumerate_gather_witnesses.py "$val" "$addr" "$refs" "$out" "$star"
twice scripts/bound_monotone_gathers.py "$star"
twice scripts/predict_gather_context.py "${args[0]}" "$paired" "$val" "$star"
twice scripts/bound_gather_context.py "$star"
twice scripts/bound_default_gather.py "$star"
twice scripts/bound_gather_ties.py "$val" "$star"
```

Verify existing records against the aggregate reports using the commands below. Both calibration commands recompute the optima. The [daily log](../reports/daily/2026-12-20.md) lists the archived receipts.

```bash
nice -n19 "$py" -B scripts/diagnose_cycle_arcs.py "$val" "$addr" "$refs" "$out" "$star" --published
nice -n19 "$py" -B scripts/grade_cycle_residuals.py "$val" "$addr" "$refs" "$star" --published
nice -n19 "$py" -B scripts/bound_monotone_gathers.py "$star" --published
nice -n19 "$py" -B scripts/bound_gather_context.py "$star" --published
nice -n19 "$py" -B scripts/bound_default_gather.py "$star" --published
nice -n19 "$py" -B scripts/bound_gather_ties.py "$val" "$star" --published
"$py" -B scripts/plot_monotone_gathers.py
```
