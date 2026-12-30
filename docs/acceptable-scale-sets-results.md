# S363. How often does the model choose an attainable scale?

[Protocol](acceptable-scale-sets.md) · [Counts](../reports/scale_set_scores.csv) · [Paired outcomes](../reports/scale_set_pairs.csv) · [Decision](../reports/scale_set_gate.csv) · [Figure](../paper/command_precision.svg)

## Fixed inputs and supervision

All 500 development images produced plans. We kept the generated layout and [Aligned](shared-command-state-results.md) decisions, including the stitch addresses, directions, operation types, donor sides and gather classes. Median recovered the original Aligned outputs design by design. Of 500 plans, 358 had at least one adjustable bundle. A choice changes the shared scale of its varying entries and leaves constants fixed. No validation interval enters the reader. Each arm recovered the same 336 signed sewing orders, 211 exact discrete boundaries, 234 sets of operation types and 217 sets including donor sides.

From 10,000 training designs, 7,573 supplied 55,396 variable observations across 1,361 group identities. Each target is the set of indices satisfying all varying requests in its bundle at 3 mm. There were 780 distinct sets including the empty set, which occurred 3,389 times. The training median missed 42,552 observations. Joint, Independent and Layout each used 2,344,564 parameters, the same initial weights (ff1fcee4), batch order and 18 epochs. Layout removes the direct image features while retaining the predicted layout. Shift rotates the direct features by 250 positions at inference. Frequency uses the most often acceptable training index per group. Marginal uses Joint's weights but chooses each index separately.

## Complete designs

Success requires all requests under one consistent signed correspondence. The stricter column also requires the exact discrete boundary. The last column pairs Joint against each row on the signed criterion.

| Reader | Signed and within 3 mm | Also exact boundary | Joint gains / losses |
|---|---:|---:|---:|
| Median |122|82|8 / 6|
| Frequency |124|84|6 / 6|
| Joint |124|83|—|
| Independent |122|83|6 / 4|
| Marginal |120|80|4 / 0|
| Layout |126|85|3 / 5|
| Shift |123|83|6 / 5|

Joint changed choices on 351 designs relative to Median. Its net gain was 0.40 percentage points (95% interval across 325 contour clusters, −0.97 to +1.97). The difference from Frequency was 0.00 [−1.78, +1.74]. Compared with Independent, it gained 0.40 [−0.59, +1.62]. Joint and Marginal differed on 270 designs, with a gain of 0.80 [0.19, 1.63] for Joint. Both component comparisons met the registered strict count criteria. The primary decision required five additional successes over Median and improvement over Frequency. Neither occurred. Direct visual benefit also failed its criterion. We retain Aligned for subsequent comparisons. This is a repeatedly used development split.

## What the menu could express

The grader may use reference intervals. It intersects the acceptable indices across all requests in a bundle, checks signed cyclic matches and combines compatible assignments across components. A design cannot pass by choosing different indices for different requests in the same bundle. This diagnostic bounds selection before coordinate fitting.

* Of the 500 designs, 283 already failed the donor-inclusive structural criterion.
* Of the other 217, one could not pass within the continuous training range. Fourteen more could pass in that range but lacked a simultaneous five-bit solution.
* The remaining 202 had a solution among the 32 choices per bundle. Joint recovered 124, leaving 78 feasible misses.

On 111 unfamiliar contours all seven readers recovered seven programs, with ten grid-feasible and twelve continuously feasible. On 42 unfamiliar multigraphs all recovered one, the only grid-feasible program. Two were continuously feasible. These are separate subsets of the 500. Unfamiliarity here refers to the training split.

Better scale resolution alone could recover at most fourteen additional designs within the training range beyond the current menu's ceiling. The larger question is whether image evidence distinguishes different acceptable sets for the same structural choices. On unfamiliar graphs even perfect grid selection has no headroom under Aligned. A test of graph recovery there needs to change earlier predictions.

## Exact decision and pruning

For a fixed design, let $w_h$ be the probability of hidden state $h$. Let $s_{hj}(k)$ be the sum of predicted set probabilities at bundle $j$ over the labels containing scale index $k$ under that state. For a vector of choices $x$, the objective is

$$
F(x)=\sum_h w_h\prod_j s_{hj}(x_j).
$$

The marginal decoder maximizes a product of marginal probabilities instead. The joint search starts with a common feasible assignment from marginal decoding or a single-state maximizer, whichever scores highest. Call its value $L$. Let $D_j$ be the domain remaining at a node. Every global optimum in the node has posterior state weights $p_h$ satisfying

$$
p_h=\frac{w_h\prod_j s_{hj}(x_j)}{F(x)}
\quad\text{and}\quad
p_h\le u_h=\min\left(1,\frac{w_h\prod_j\max_{k\in D_j}s_{hj}(k)}{L}\right).
$$

Consider changing one chosen scale $k$ to another $l$. Define $d_h=\log s_{hj}(k)-\log s_{hj}(l)$. At a global optimum, $\sum_h p_h d_h\ge0$. Otherwise Jensen's inequality gives $F(x_{j\leftarrow l})/F(x)=\sum_h p_h\exp(-d_h)>1$. If $a=\min_h d_h$, then

$$
\sum_h p_h d_h\le a+\sum_h u_h(d_h-a).
$$

A strictly negative upper bound disqualifies $k$ in that node. Compare against all original alternatives, even alternatives outside the node. The incumbent seeks a global optimum, so such a comparison is valid. Tighten the domains until stable and branch when more than one candidate remains. The code computes the bounds in log space with outward slack and retains near ties. A candidate covered by no label is excluded before taking logarithms. If a bundle admits no positive-probability candidate, all assignments score zero and the decoder keeps medians.

The [reference implementation](../experiments/structure/scale_sets.py) uses dominance and a product bound. The [additional necessary condition](../experiments/structure/posterior_scale_search.py) changes the search cost, preserving the same objective. This argument applies to a finite positive mixture of products. It does not make the model probabilities calibrated or establish a new general optimization result.

## Reproduction

Use a clean study root with the frozen [image plans and Aligned predictions](shared-command-state-results.md#reproduction) and the S363 training intervals. Use the single-thread environment, variables and shell functions from [S356](both-endpoints-results.md#reproduction). Preserve the order of the 500 development images.

```bash
run train_scale_sets "${train[@]}" --first
run train_scale_sets "${train[@]}" --first
run train_scale_sets "${train[@]}"
sets=("${images[@]}" "${views[@]}" "$(receipt scale_set_fit)")
stages predict_scale_sets "${sets[@]}"
check=("$star" "$paired" "$refs" "$data" "$(receipt scale_set_exact)")
stages grade_scale_sets "${check[@]}"
run predict_scale_sets "${sets[@]}" --full --published
run grade_scale_sets "${check[@]}" --full --published
python -B scripts/plot_command_precision.py --check
python -B -m pytest -p no:cacheprovider -q tests/test_scale_set*.py tests/test_posterior_scale_search.py
```

The two pilot fits reproduced f8ffae27. The full fit is 328adfc4. Pilot and full predictions use 145ed169 and 7e3983be, and grades use 4ad7d3f9 and 4248ab06. The initial decoder in 7022d652 completed pilot 1bfcbff0 but stalled at design 169 of the full run. We stopped that job before scoring. With the same weights and options, 04caf479 reproduced the first 168 choices, inputs and programs in a separate archive. All 500 predictions replayed. The maximum recorded search count was 1,018 nodes. The tests also compare small instances against enumeration.
