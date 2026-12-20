# Joint decoding changes few complete instruction sets

[Protocol](joint-command-choice.md) · [Decoder](../scripts/decode_joint_commands.py) · [Counts](../reports/jointchoice_scores.csv) · [Changes](../reports/jointchoice_changes.csv) · [Decision](../reports/jointchoice_gate.csv)

**Keep structural marginalization (Sum).** With the same Typed weights, committing to one operation vector while selecting each connection added one full program in each of two fits and none in the third. Across the 500 images the average increase was 0.67 designs, below the five required to advance. Correct panel multigraphs fell by one design on average. The stronger improvement came from using predicted instructions after the connections were fixed.

![Effect of committing to commands on exact structural and numerical outcomes](../paper/joint_commands.svg)

## What differs between the two optimization problems?

The [matched training study](typed-repeat-results.md) used images to score a choice for each panel slot and each possible panel pair. Each choice specifies either a panel mask or a bundle of stitches. The exact cover constraints require each marked edge to occur in one stitch and every unmarked edge in none. On all three training arms the original decoder pooled scores over the operation vectors available for each bundle.

Let $b$ denote one structural option and $z_{b,r}$ its image logit for an operation vector $r$. The vector contains the operation types, directed sides and a distinction between 1.1 gathers and other ratios. Amounts are fixed by training medians within that vector. Write $S_b$ for the original score and $J_b$ for the new score.

$$
S_b = \log\sum_r \exp z_{b,r}, \qquad
J_b = \max_r z_{b,r} = S_b + \log\max_r p(r\mid b,x).
$$

The constraints depend only on structure. For any feasible structural assignment, operation choices in different bundles can therefore be maximized independently. Maximizing the sum of $J_b$ gives a joint mode of the model over the feasible named assignments. Sum instead maximizes structural mass after summing out operations. Both emit the highest-scoring operation vector at every selected bundle. They use the same training estimates of numerical values.

For example, a structural choice with mass 0.6 split evenly between two sets of instructions beats a single-vector choice of mass 0.4 under Sum. Joint favors the second because 0.4 exceeds 0.3. Every option with one vector has a zero adjustment. Replacing an ambiguous option with a single-vector one can raise the objective without resolving the ambiguity. **Shift** preserves the image's structural scores and the commands eventually emitted. It imports only the adjustment from the image 250 places away, wrapping around the 500 cases.

Typed learned the declared vectors, Shuffled learned a fixed within-option permutation, and Marginal optimized only the pooled structural loss. A fine vector under Marginal is unconstrained by the training label. Its confidence is useful as a control for the parameterization. A training-mode lookup provides the reference-free command baseline for Marginal.

## Evaluation

We froze all nine fits, the input order and candidate constraints. The controls and predictions were checked on the original 16 pilot ranks before full grading. Within each of 500 images there are three seeds and seven combinations per seed. Each model produces a single plan. Analyses keep all failures in the denominator. The 111 unfamiliar signed contours contain 42 unfamiliar multigraphs. These are training novelty strata. Panels come from named slots, so this test cannot establish coverage outside the source library.

The anonymous multigraph preserves stitch multiplicity, self-seams and isolated panels. Signed sewn order adds the cyclic order and reversal bits of occupied edges. Exact contour also preserves the free edges. A role pass needs the operation and donor correct on every stitch under one consistent map. Full adds the original numerical test at 3 mm on the reference receivers. No drawing coordinates, assignment costs, T2 outcomes or 3D behavior enter this comparison.

Each paired difference first averages the three fitted contrasts for a given input. Intervals use 10,000 bootstrap draws with seed 1212, resampling images or groups of identical signed reference contours. The counts are descriptive on a reused development cohort and conditional on these weights. The interaction contrasts in the [paired table](../reports/jointchoice_contrasts.csv) subtract the decoding change in a control model from the decoding change in Typed. In the combined comparison, Typed Joint uses the emitted vector and Marginal Sum uses the training mode. The other comparisons use the vector unless explicitly marked as mode.

## Paired development results

We verified all 10,500 plans and 292,468 stitch commands against the stored image logits and training options. No proposal failed. Each row gives counts out of 500 for Sum followed by Joint. These are discrete predictions before geometric construction.

| Seed | Multigraph | Sewn order | Order and roles | Order and all amounts | Exact contour | Contour and all amounts |
|---|---:|---:|---:|---:|---:|---:|
| 1212 | 308 → 306 | 296 → 294 | 199 → 201 | 113 → 114 | 180 → 177 | 74 → 75 |
| 1214 | 315 → 316 | 303 → 305 | 204 → 206 | 112 → 113 | 187 → 186 | 70 → 70 |
| 1215 | 313 → 311 | 305 → 302 | 201 → 201 | 112 → 112 | 188 → 187 | 71 → 71 |

Relative to Sum, Joint gained 0.13 percentage points on full sewn programs (95% contour interval 0.00 to 0.35) and lost 0.20 on multigraphs (−0.59 to 0.07). Relative to Shift it gained 0.33 points on full sewn programs (0.07 to 0.64). The comparison to Shift is sensitive to the current image, but the gain over Sum was small. With Shuffled training, switching to Joint changed multigraph counts by +2, 0 and −1. The three-seed interaction for graph recovery was −0.27 points (−0.87 to 0.26). We cannot conclude that operation supervision improves choice of graph.

Joint changed 26, 17 and 19 structural plans under Typed. Across these 1,500 image and fit combinations, 15 plans lost stitches and three gained stitches, for a net change of −43 stitches. Selected bundles with more than one observed operation vector decreased by 4, 3 and 14. This is consistent with a preference for less ambiguity. It does not identify the cause of an individual count error.

On the 111 unfamiliar contours, complete sewn program counts changed from 2 to 2, 2 to 3 and 1 to 1. No Typed decoder recovered all commands together with an exact boundary on these inputs. On the 42 unfamiliar multigraphs, graph recovery remained at 5, 6 and 5 and neither decoder recovered a full sewn program. Only one of the two added sewn programs across fits was on an unfamiliar contour.

## Where did the difference from a training lookup arise?

We performed a [post hoc decomposition](../scripts/decompose_joint_commands.py) on the same sealed rows. Start with Marginal Sum and its most frequent training vector for each selected bundle. Change the trained model while keeping this lookup. Then use the Typed predictions on the same plans. Finally use Joint to choose the structure. The differences add exactly on each input and seed. Their distribution across steps depends on the order of replacement.

| Successive changes | Full sewn programs by seed | Mean change per 500 | Percentage points, 95% contour interval |
|---|---|---:|---:|
| Marginal Sum with lookup | 107 / 104 / 102 | — | — |
| Typed Sum with lookup | 106 / 102 / 106 | +0.33 | +0.07 [−0.69, 0.82] |
| Typed Sum with predictions | 113 / 112 / 112 | +7.67 | +1.53 [0.43, 2.76] |
| Typed Joint with predictions | 114 / 113 / 112 | +0.67 | +0.13 [0.00, 0.35] |

On fixed Typed Sum plans, switching from lookup to prediction gave 28 gains and five losses across fits. After averaging within image, 13 designs improved and four deteriorated. Requiring the full boundary reduced this step to +0.67 points [−0.19, 1.66]. On the 111, only one distinct design improved on the sewn test in this step. The large gain of 9.93 points on roles alone shrank to 1.53 when amounts were tested. See [seed counts](../reports/jointpath_totals.csv) and [paired decomposition](../reports/jointpath_steps.csv). This compares coherent cyclic maps. The earlier [relaxed assignment test](typed-capacity-results.md) allowed different correspondences and cannot be substituted here.

## Reproduction

Use the [frozen training environment](typed-links-results.md#reproduction) and [all three matched fits](typed-repeat-results.md). The prediction driver never opens evaluation labels. Its first argument group is the four paths in `d`. The output tree must contain the original typed plans, repeated fits, repeated plans and their independent grades. The first two commands generate and grade in a fresh tree. For the saved installation, start at the third command. An optional full optimization replay uses `--replay` on the prediction driver.

```bash
twice scripts/decode_joint_commands.py "${d[@]}" "$paired" "$star"
twice scripts/grade_joint_commands.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/check_joint_choices.py "${d[@]}" "$star"
nice -n19 "$py" -B scripts/grade_joint_commands.py "$star" "$paired" "$refs" --published
"$py" -B scripts/plot_joint_commands.py
```

The [independent check](../scripts/check_joint_choices.py) reconstructs the occupied ports, pair orientation, emitted vector, modal vector and objective change from the fitted logits. It checks dominance over the baseline under the new objective, without rerunning the optimizer. The [grader](../scripts/grade_joint_commands.py) reproduces the original structural scores before checking anonymous instruction matches. Only aggregate tables and the figure leave the server.

For the post hoc analysis, reproduce the sealed grades at the recorded revision before running the following commands. The table columns `gains` and `losses` count image and seed combinations. The design columns count signs of the per-image mean changes.

```bash
twice scripts/decompose_joint_commands.py "$star"
nice -n19 "$py" -B scripts/decompose_joint_commands.py "$star" --published
```

The [paired drawing follow-up](command-transfer-results.md) traces the Sum reader gains through independent verification and tests a second set of geometric constraints on the same emitted program.
