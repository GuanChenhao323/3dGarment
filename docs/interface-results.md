# Recombining training designs at compatible sewing interfaces

## Structure from a single image

The [registered development comparison](interface-swaps.md) exchanges the lower part of one training example with that of another only when both have the same connections across the cut, down to the exact directed edge indices. It uses a structured target. In [CutMix](https://arxiv.org/abs/1905.04899), image patches determine label weights through their area. Here each panel and each internal seam bundle inherits its entire label from one source. The cut itself is unchanged. A shared exact-cover decoder still has to select every boundary and stitch at inference.

The split uses garment-specific training names. A regional feature can see other parts through the frozen encoder, and a feature exchange need not describe a realizable image. This experiment tests how an existing named planner generalizes within its vocabulary. It cannot establish expression outside that vocabulary. [Suzuki and colleagues](https://arxiv.org/html/2612.24894v1) give their model part names selected by a person in their photographic comparison, then use a waist measurement and a length correction for fabrication. Our planner must infer the panel set from the image alone. The comparison here keeps that information fixed across models.

All three new fits saw 10,000 original designs and 10,000 additional presentations per epoch over the same 18 orders. Replay adds intact donors. Vertical takes the lower two regional features from the donor. Horizontal uses its right two features and the same recombined labels, a control for spatial alignment. Local and Mixed are the archived models with half as many presentations. Each fit has 1,217,066 parameters. The development set has been reused for model decisions.

| Training input | Both counts | Multigraph | Signed sewn order | Exact contour | Graph on 42 novel graphs | Exact on 111 unseen contours |
|---|---:|---:|---:|---:|---:|---:|
| Vertical | 337 | 328 | 316 | 189 | 6 | 6 |
| Replay | 325 | 313 | 301 | 178 | 3 | 5 |
| Horizontal | 314 | 304 | 294 | 177 | 1 | 4 |
| Local | 337 | 325 | 307 | 184 | 5 | 9 |
| Mixed | 325 | 316 | 301 | 177 | 6 | 6 |

All 500 plans were valid in each arm. Vertical gained 30 correct multigraphs and lost 15 against Replay, a difference of 3.0 percentage points. The paired 95% interval was +0.4 to +5.6 points by design and +0.41 to +5.73 by signed contour cluster. Against Local it gained 24 and lost 21, +0.6 points with a design interval of −2.0 to +3.2. The [screen](../reports/swap_gate.csv) justified testing transfer to geometry. The evidence for a gain over the best earlier graph predictor is weak.

[Per-cohort scores](../reports/swap_scores.csv) · [Paired effects](../reports/swap_pairs.csv)

## Where additional labels help

Of 5,500 training garments with both parts present, 5,167 could exchange with a different source within one of 685 interface groups. The sampled combinations grew the [training inventory](../reports/swap_inventory.csv) from 1,814 to 3,557 distinct panel multigraphs and from 3,533 to 8,783 exact signed contours. Of 111 unseen validation contours, 33 appeared in the enlarged inventory and Vertical recovered four of them. It recovered two of the remaining 78. New training support alone does not ensure selection.

| Diagnostic on 42 designs | Reachable targets | Additional targets | Vertical hits among reachable |
|---|---:|---:|---:|
| Sampled exchanges | 18 | 18 | 4 |
| All exact-interface exchanges | 18 | 0 | 4 |
| Re-indexed crossings within the original vocabulary | 22 | 4 | 5 |
| Allow new crossing options too | 35 | 13 | 6 |

The [exhaustive test](interface-closure.md) increases the named inventory from 12,932 sampled plans to 20,349 with identical crossing bundles. It adds no novel target graph. Pairing existing ports by panel pair, direction code and sorted position increases support. The 13 additional cases in the final row require a new crossing option **under this construction**. They may still be expressible with a different decomposition. The trained model itself recovered one of them. All [witnesses](../reports/swap_closure.csv) were checked for multigraph isomorphism including multiplicity, loops and isolated panels. None was supplied to a generator.

## What repeats across fits?

The [initialization check](interface-seeds.md) left the training order and donor pairs fixed. We reproduced both original pilot loss trajectories and weight tensors before adding two initializations. All three fits saw the same development images.

| Seed | Vertical graphs | Replay graphs | Paired gains / losses | Vertical exact | Replay exact | Novel graphs V / R | Unseen exact V / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1212 | 328 | 313 | 30 / 15 | 189 | 178 | 6 / 3 | 6 / 5 |
| 1214 | 332 | 320 | 34 / 22 | 193 | 183 | 4 / 6 | 5 / 6 |
| 1215 | 317 | 310 | 33 / 26 | 180 | 176 | 4 / 4 | 2 / 9 |

Averaging within image before 10,000 paired resamples, the graph difference was +2.27 percentage points (95% interval +0.27 to +4.27 across designs, +0.26 to +4.33 across reference contour groups). The exact signed contour difference was +1.67 points (−0.07 to +3.33 across designs). The [structural consistency screen](../reports/swap_consistency.csv) passed for these particular fits. These intervals do not account for selecting the experiment on this development set or capture all variability across training runs.

The 42 novel graph cases averaged +0.79 points (−6.35 to +8.73 by design). Exact recovery on the 111 unseen contours averaged −2.10 points (−4.80 to 0). The overall benefit can coexist with poorer recovery on rare structures. Neither the inventory growth nor the average graph gain establishes generalization to new garments.

[Seed counts](../reports/swap_seeds.csv) · [Design and cluster intervals](../reports/swap_means.csv)

## Following the first fit through construction

![Training support, graph selection and complete drawing checks](../paper/interface_transfer.svg)

The [transfer test](interface-drawing.md) fixes the image-conditioned drawing model, Separate instruction readout and 10 mm projection for every plan. Separate can request equality or gathers and lacks a distinct ease operation. The study evaluates the structural intervention under that constraint. It does not compare two instruction representations. The archived Mixed arm is Joint with Separate. We reproduced its pilot drawings and scores. Reusing identical action streams within the same image left 697 additional drawings to construct. Every method produced 500 valid outputs.

| Input | Complete pairing | T2 | Complete and T2 | Verified | Verified and correct instructions | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vertical | 187 | 180 | 120 | 116 | 60 | .7423 | .7681 |
| Replay | 182 | 181 | 116 | 113 | 61 | .7415 | .7700 |
| Horizontal | 179 | 180 | 115 | 113 | 58 | .7408 | .7595 |
| Local | 180 | 178 | 114 | 111 | 59 | .7425 | .7612 |
| Mixed | 184 | 181 | 118 | 115 | 60 | .7410 | .7694 |

T2 can pass with incomplete correspondence. Verification also requires every reference seam to match, directed errors within 3 mm, a clean cutting check and stable correspondence after projection. The instruction column requires recovery of the full reference program and satisfaction of the generated requests on that same drawing. Against Replay, Vertical gained seven verified drawings and lost four (+0.6 points, 95% cluster interval −0.65 to +1.95). It gained one joint success and lost two. Its projection corrected 57 seam violations and introduced five, versus 49 and three. The largest mean fidelity loss across the three gate controls was 0.00191 in F1. The [transfer gate](../reports/swap_draw_gate.csv) failed on verification uncertainty and the joint count.

Of 30 graphs recovered only by Vertical against Replay, 24 failed full correspondence. Three matched completely but failed T2. The other three were verified and none passed the joint test. Among 15 graph losses, Replay had only one complete correspondence and zero verified drawings. Among the 298 correct graphs shared by the two arms, each verified 113 designs. No arm achieved complete correspondence on any of the 42 new multigraphs. On the 111 unseen contours Vertical and Replay both verified six designs and both achieved three joint successes.

[Scores and failure counts](../reports/swap_draw_scores.csv) · [Paired effects](../reports/swap_draw_pairs.csv) · [Changes by graph outcome](../reports/swap_draw_changes.csv)

## Does the geometry support the recovered graph?

We inspected the 30 gains and six correct novel graphs after scoring (32 distinct designs). This [assignment diagnostic](../reports/swap_assignment.csv) compares the independent minimum total shape cost against the least cost among all panel permutations preserving the stitch multigraph. The cost uses centered, sampled panel outlines and Chamfer distance. At equal panel cost, we check whether all seams can be preserved at minimum edge cost. Neither reference lookup changes a score.

Of the 24 incomplete gains, 23 required a positive panel cost increase above the numerical tolerance of 1e−8. One required an edge cost increase at tied panel cost. No search hit its 20,000-permutation limit. Among the 23 panel conflicts, 19 already had the correct oriented cyclic stitch order, including 11 with the correct free edges as well. All six correctly predicted novel graphs had a panel conflict, including two exact signed contours. An exact contour here describes combinatorial structure. It says nothing about panel dimensions.

Keep the original generator as the comparison control. Further trials should test whether a drawing model conditioned on both partners can preserve panel identity under independent shape matching. Count panel conflicts and whole verified programs on the same images. A favorable reassignment using the target graph is only a diagnostic. Increasing the number of exact-interface swaps cannot address these observed assignment costs by adding missing target graphs.

## Reproduction

Use the private paths and shell function from [the structural experiments](typed-links-results.md#replay), the heads array from [redraw replay](redraw-replay.md), and the sealed [Local model and regional features](quadrant-results.md). Run from the research checkout on a single CPU thread. Use a fresh destination for fitting. With sealed outputs already present, use the five commands with `--published`.

```bash
export CUDA_VISIBLE_DEVICES=""
tower="$v/features"
twice scripts/train_interface_swaps.py "${d[@]}" "$paired" "$tower" "$star"
twice scripts/decode_interface_swaps.py "$f/features" "$tower" "$star"
twice scripts/grade_interface_swaps.py "$star" "$paired" "$refs"
twice scripts/check_interface_closure.py "$star" "$paired" "$refs"
twice scripts/draw_interface_plans.py "${d[@]}" "${heads[@]}" "$star"
twice scripts/grade_interface_drawings.py "$star" "$paired" "$refs"
twice scripts/repeat_interface_plans.py "${d[@]}" "$paired" "$tower" "$star"
twice scripts/grade_interface_repeats.py "$star" "$paired" "$refs"
twice scripts/audit_interface_gains.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_interface_swaps.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/check_interface_closure.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/grade_interface_drawings.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/grade_interface_repeats.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_interface_gains.py "$star" "$paired" "$refs" --published
"$py" -B scripts/plot_interface_transfer.py
```

The private archives under the study root are `swap_fit`, `swap_plans`, `swap_checked`, `swap_closure`, `swap_draw`, `swap_transfer`, `swap_seed_fit`, `swap_seed_plans`, `swap_seed_grade` and `swap_assignment`. The [log](../reports/daily/2026-12-18.md) records the earlier stopped grading pass and the final receipts. The verification commands recompute structural scores and compatibility witnesses from frozen predictions and training labels. For the drawing comparison they reproduce the tables from all sealed independent assessments. They do not require model training. Neither the 2,000 reserved inputs nor external test designs entered this development study.
