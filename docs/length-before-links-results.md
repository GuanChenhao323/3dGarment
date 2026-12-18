# Predicting cut lengths before choosing seams

We compared seven selection policies on the same 500 development images. Predicting local lengths from an image improved their individual accuracy. The proposed ranking gained seven correct stitch graphs and lost seven. We stopped before drawing, as specified in the [decision rule](length-before-links.md).

![Structural selection and controlled pairing tests](../paper/edge_budgets.svg)

## Blind ranking

The [Joint planner](conditional-link-results.md) generates the panel set, occupied edges and partners from each image. We reused its structural scores and four feasible plans per image, including all 388 archived search lists. The 112 additional lists used the same search. All 500 lists reached four plans. Original choices agreed with the prior scores on every design. No reference roster, mask, length or connection entered selection. This planner can combine known local options in new ways but cannot create arbitrary local masks.

For each of 862 sewn panel options we regressed log cut lengths on frozen Joint features using the same 10,000 training designs. The readout was independent of the proposed partner given the image and the local mask. It saw 603,324 occupied positions including 148 lengths floored to 0.1 mm. A training lookup supplied operation type, direction and amount from program declarations or from measured labels. For each seam we subtracted the penalty at training geometric means from the penalty at the two estimated lengths. The penalty rises linearly from zero at a seam-line residual of 3 mm to one at 13 mm. We added the sum to the original structural cost. The ranking and all instructions were sealed before evaluation.

| Selection | Both counts | Multigraph | Signed sewn order | Full contour graph | Unseen contour, graph / 111 | Novel graph / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 325 | 316 | 301 | 177 | 37 | 6 |
| Declared | 326 | 316 | 301 | 177 | 37 | 6 |
| Measured | 325 | 315 | 301 | 176 | 37 | 7 |
| Equal | 328 | 319 | 304 | 179 | 37 | 6 |
| Shift image for lengths | 328 | 320 | 304 | 179 | 40 | 6 |
| Omit mean subtraction | 325 | 315 | 301 | 178 | 36 | 6 |
| Mean seam penalty alone | 268 | 257 | 244 | 150 | 21 | 2 |
| Any proposal per metric | 393 | 375 | 350 | 209 | 54 | 14 |

Counts in the first four columns are out of 500. Multigraph agreement ignores panel labels but preserves repeated joins and self-links. Signed order adds cyclic order of sewn edges and flip. The full contour graph includes unsewn edges too. It is a structural comparison, without geometric coordinates. Novelty is relative to training. The final row queries the target separately for each metric. Of the 184 Joint misses, 59 had a correct proposal and 125 did not. On novel graphs the corresponding counts were 8 and 28.

Declared switched 28 choices against Joint, with seven incidence gains, seven losses and 14 unchanged verdicts. The difference was 0.0 percentage points with a paired 95% bootstrap interval of −1.4 to +1.4 points across designs and −1.59 to +1.59 across 325 target contour clusters. Against Measured, only seven choices differed, with three gains and two losses (+0.2 points, design interval −0.6 to +1.2). Against Equal there were zero gains and three losses. Shifting only the length features to the next image produced four more correct graphs than Declared. The small differences offer no support for improved selection from program supervision.

[Counts](../reports/budget_scores.csv) · [Paired comparisons](../reports/budget_pairs.csv) · [Decision](../reports/budget_decision.csv)

## What the length estimates capture

The first plan had 4,954 sewn panel options across the cohort. Of these, 3,582 matched a target panel by name and full occupancy mask on 463 designs. This condition permits partner errors. All matched options occurred more than once in training. Mean absolute error on their 19,260 edges was **47.066 mm** from the image, **59.489 mm** from the training geometric mean and **71.681 mm** from the shifted image. On 2,712 matched edges in the novel group the corresponding errors were 65.174, 75.534 and 94.609 mm. This analysis omits unmatched masks and says nothing about their accuracy.

Among 375 lists with both correct and incorrect graphs, removing the structural cost and comparing the best length term in each class favored a correct graph 42 times, favored an incorrect graph 168 times and tied 165 times. This minimum comparison gives the larger class more chances. The shifted control also favored a correct graph 42 times. The structural cost matters, as dropping it and using mean raw loss reduced hits to 257.

[Local errors](../reports/budget_local.csv) · [Cost comparisons](../reports/budget_margins.csv)

## What a controlled swap can test

We [compared the lowest structural cost correct and incorrect plans](length-discrimination.md) on the same 375 images. Knowing just the correct counts could separate 371 pairs. Only 202 pairs differed in named endpoint partners when ignoring flip and boundary masks. Only ten had any changed link whose two panel masks were identical across the alternatives. Nine also had such a link with both masks matching the target. None formed a closed reassignment of shared edges as defined in the protocol. This is consistent with the [fixed-mask invariants](conditional-link-results.md). Comparing partners on fixed edges has very limited scope for choosing between these proposals.

We then constructed a separate test using reference connections. We found 6,584 of 14,266 reference joins between distinct panels whose two masks matched the first plan. For every pair of joins between the same two panels we swapped their partners. We fixed the instructions on one side and scored the true and crossed pairings. We repeated with the other panel fixed. This yielded 3,159 swaps in 413 designs and 6,318 directional trials, including ties. A trial wins if the original pair has strictly smaller total penalty, with a tolerance of 1e−8. Net preference averages wins minus losses divided by trials within each design and then averages across eligible designs. Directions and swaps within a design are dependent.

With the **true requests** and image estimates the net preference was 0.510 overall. Training geometric means did better at 0.550, while shifted images gave 0.455. For the 123 designs with swaps involving at least one ease or gather request, image estimates reached 0.674 on those trials versus 0.567 for the means. With **true lengths and requests**, these 1,706 trials gave 1,570 wins, 136 ties and no losses. Requiring equality instead gave 1,148 wins, 334 ties and 224 losses. Nine of the 19,260 matched reference edges had zero length. The diagnostic used the same seam formula at zero without excluding them. Positive predictions remained mandatory.

[Overlap and coverage](../reports/swap_length_coverage.csv) · [All controlled swaps](../reports/swap_length_pairs.csv)

## Can the model predict the request before seeing a partner?

The [one-sided predictor](anchor-instructions.md) used the same 603,324 training endpoints. At each of 7,546 distinct panel name, mask and edge-index keys we selected the modal operation and side, then the median log amount within that class. The two tables differed only in supervision. Each instruction stayed fixed on its anchor edge when changing the proposed partner. Unlike the full graph ranking above, this test supplies the four endpoints and both alternatives. The predictor does not know which alternative is correct. The reference labels define the strata only after prediction.

| Instruction source, image lengths | All eligible designs (413) | Two equal seams (413) | Includes ease or gather (123) |
|---|---:|---:|---:|
| Assume equality | 0.4990 | 0.4891 | 0.5876 |
| Measured labels | 0.5081 | 0.4840 | 0.6964 |
| Program labels | 0.4990 | 0.4773 | 0.6723 |
| Reference request | 0.5097 | 0.4891 | 0.6742 |

These are net preferences, not percentages of correct designs. The last two columns can include the same design. On directed trials the program table exceeded equality by 0.0846 (paired 95% interval 0.0116 to 0.1595) and trailed measured labels by 0.0241 (−0.0527 to 0.0031 for program minus measured). On plain trials, program labels lost 0.0118 against equality. Overall they trailed measured labels by 0.0091 (−0.0148 to −0.0041). Each interval resamples eligible designs with replacement 10,000 times at seed 1212. The reference row scores the original request under noisy length estimates. Another instruction can compensate for a prediction error and score better without recovering the intended operation.

[Trial counts](../reports/edge_request_scores.csv) · [Paired differences](../reports/edge_request_pairs.csv)

## Decision

Neither method passed its screen. Even in the selected swap task the advantage over equality on directed joins did not require program supervision. The real proposals usually changed counts or local masks. We will retain these controls and stop tuning fixed-edge ranking. The next useful test must allow structural alternatives to enter before the count and occupancy decisions are fixed, then check the full drawing and independent request recovery. Neither these selections nor the artificial swaps measure T2, physical assembly or out-of-library design freedom. The reserved experiment is separate.

## Replay

Use one CPU thread and the original private inputs of the [image planner](typed-links-results.md#replay), [graph search](bundle-graph-search.md) and [training address table](stitch-source-results.md). The two training manifests differ. The geometry and program training streams must match byte for byte. The commands below are for a fresh run with upstream artifacts. On a populated server run only the three published checks to recompute case scores and compare exported tables. See [run receipts](../reports/daily/2026-12-19.md).

```bash
set -e
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
f="$v/project_6eb8869/full"
d=("$f/features" "$f/data" "$f/fit" "$v/plain_fb1ddfe/full/fit")
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
search="$star/../graph_search_54b8b237/blind"
fit="$HOME/sim_outputs/stitch_8b_fb129a5/address_65cde9b2/fit"
cpu=(nice -n19 "$HOME/venvs/sewable/bin/python" -B)
twice() {
  "${cpu[@]}" "$@" --first && "${cpu[@]}" "$@"
}
twice scripts/fit_edge_budgets.py "${d[@]}" "$paired" "$star"
twice scripts/rank_edge_budgets.py "${d[@]}" "$paired" "$star" "$search" "$fit"
twice scripts/grade_edge_budgets.py "$star" "$paired" "$refs"
twice scripts/probe_length_swaps.py "$star" "$paired" "$refs"
for stage in pilot fit first all; do
  "${cpu[@]}" scripts/anchor_instructions.py "$star" "$paired" "--$stage"
done
"${cpu[@]}" scripts/grade_edge_budgets.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/probe_length_swaps.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/anchor_instructions.py "$star" "$paired" --published
"${cpu[@]}" scripts/plot_edge_budgets.py
```
