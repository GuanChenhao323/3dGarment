# Can image-specific interactions between panel degrees improve layout selection?

## What changes

Joint predicts local panel masks and stitch bundles from an image, then selects a legal layout. In [S398](degree-forest.md) a separate image network predicts the two degrees together for each of 74 panel pairs chosen on the 10,000 training designs. Each prediction is a probability table. The network adds 4,029,901 parameters and 18 training epochs. Every new arm keeps Joint's structural vocabulary, unary scores, sewing constraints and instruction readout. This compares ways of using extra predictions. It is a development experiment on a slot planner, outside the [reserved 8B comparison](reserved-e1.md).

Let $p_i$ denote the original degree probabilities for panel $i$, obtained by summing mask probabilities. Let $K_{ij}$ be a predicted table with 1% uniform mixture. We find a positive diagonal rescaling $P_{ij}$ of $K_{ij}$ with row sums $p_i$ and column sums $p_j$. For a choice of degrees $d$, the added score is

$$L(d) = \sum_{ij \in F}\log \frac{P_{ij}(d_i,d_j)}{p_i(d_i)p_j(d_j)}.$$

Multiplying the independent distribution by $\exp L$ leaves every panel marginal unchanged before legal coverage is imposed. To see this, root each tree and combine each child's independent factor with its edge ratio. The result is the conditional probability of the child given its parent. Summing out leaves gives one at every step. Choosing any panel as root gives its original marginal. Restricting the solutions to legal seam layouts can change these marginals.

In the integer optimization, each table has nonnegative transport variables with row and column sums given by selected endpoint states. Since each endpoint selects one state, just one cell can have mass, and its mass is one. No extra binary variables are necessary. [Tests](../tests/test_degree_transport.py) compare with enumeration and check near-degenerate inputs. The first scaling run hit 4,096 iterations before any predictions were written. We removed converged examples from the loop and raised its limit without changing tolerance. Mean, Shift and Aligned needed at most 4,864, 1,712 and 2,608 iterations respectively. Every final relative residual was below $10^{-8}$.

## Training check

Early stochastic losses were unstable. In the [training-only check](degree-forest-fit.md), summed mean negative log likelihood across the 74 tables fell from 80.2604 with empirical frequencies to 5.3176 with the fitted model in evaluation mode. It improved on all 74 tables. Of 740,000 training decisions the [top cells](../reports/degree_forest_fit.csv) were correct 724,555 times versus 527,934. This ruled out the registered reason to retrain. It says nothing about whether the calibrated interactions favor the right legal layout.

## Development results

Each cell counts complete designs. Graph checks allow relabeling and retain isolated panels, parallel stitches and loops. Signed order additionally requires cyclic ordering and flips. Full checks the command sequence including numerical tolerances on the sewn boundary. It does not evaluate the continuous drawing. Changed counts layout choices different from Joint. All four methods returned a layout for all 500 inputs.

| Group | Table source | Changed | Graph | Signed order | Full |
|---|---|---:|---:|---:|---:|
| All 500 | Joint | 0 | 347 | 336 | 117 |
| | Mean | 32 | 346 | 334 | 116 |
| | Shift | 22 | 347 | 336 | 117 |
| | Aligned | 30 | 341 | 329 | 116 |
| Unfamiliar multigraphs, 42 | Joint | 0 | 8 | 7 | 0 |
| | Mean | 8 | 9 | 7 | 0 |
| | Shift | 4 | 8 | 7 | 0 |
| | Aligned | 6 | 9 | 7 | 0 |
| New external adjacencies, 14 | Joint | 0 | 3 | 2 | 0 |
| | Mean | 4 | 3 | 2 | 0 |
| | Shift | 1 | 3 | 2 | 0 |
| | Aligned | 2 | 3 | 2 | 0 |

On the 42 designs Aligned recovered one extra graph and lost none relative to Joint. Mean recovered exactly the same nine. Neither added a signed order. Across all designs Aligned recovered two graphs and lost eight, a difference of −1.2 percentage points with a paired contour bootstrap interval of [−2.51, 0.00]. It recovered one signed order and lost eight, a difference of −1.4 points [−2.69, −0.35]. One full program was lost. These are exploratory comparisons on a repeatedly used development set. We retain Joint and do not advance the new score to drawing.

After sealing, all reference degrees could be scored. On the 42, Aligned assigned a larger interaction to the reference degrees than Shift on 31 inputs, averaging +2.166 nats over Shift. Against Mean it was higher on 24 but averaged −1.057 nats. A log interaction compares a specified set of degrees to the independent panel model. It says nothing by itself about the interaction on competing legal layouts. The 31 wins triggered the [conditional deficit analysis](degree-forest-gap.md).

[Aggregate scores](../reports/degree_forest_scores.csv) · [Paired intervals](../reports/degree_forest_pairs.csv) · [Decision](../reports/degree_forest_gate.csv) · [Reference interactions](../reports/degree_forest_evidence.csv)

## Replay

Use the frozen inputs, `draw` array, `receipt` function and single-thread environment from the [image-rival study](image-rival-margin-results.md#reproduction). Use private server storage. Predictions use no development reference file. Run training once for a fresh study, or add `--replay` to check existing weights. The 128-image pilot is separate from the first eight development predictions.

```bash
run() { local module=$1; shift; python -B -m "experiments.structure.$module" "$@"; }
run train_degree_forest "${draw[@]}" --first
run train_degree_forest "${draw[@]}" --first --replay
run train_degree_forest "${draw[@]}"
fit=$(receipt degree_forest_fit)
run check_degree_fit "${draw[@]}" "$fit"
blind=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS" "$fit")
for phase in "" "--published" "--full"; do
  run predict_degree_forest "${blind[@]}" $phase
done
plans=$(receipt degree_forest_plans)
for phase in "" "--full"; do
  run grade_degree_forest "${draw[@]}" "$REFS" "$plans" $phase
done
```

Use `--published` on the training check and `--full --published` on grading to verify the published tables. The latter rechecks the weights, reconstructs all three sets of interactions and tests the selected layouts, scores and instructions. Rerunning prediction with `--full --published` also repeats the integer searches.

| Receipt | SHA-256 of all/done.json |
|---|---|
| Fit | `13c8e8d863e49b0c4e6ff200d5aaae7c8e96bb755c0f7ebf0363f5649e3f9d76` |
| Training check | `df969e2a478bd78ea3d9d040b23af3e801f3e8c6498ea3f95554e87152d576c6` |
| Predictions | `6964e71a57279569fc2cc903fd766d95c1445220426e8fd0568155ce2c4f01ca` |
| Grades | `400b374c0fbb55b9278ba9c3f5857b292aaa2359138d678c89868f510243439c` |

## Why the extra signal rarely changes the answer

[S399](degree-forest-gap.md) was triggered by the observed difference between aligned and displaced images. We score the strongest legal solution with the target panel names and stitch counts. These restrictions are privileged. They fix every degree, so all compatible solutions receive the same interaction and the original [restricted optimum](supplied-connectivity.md) remains optimal under every arm. We checked names, loops, multiplicities and the table cells for each design. Autonomous graph success allows relabeling. Seven of Joint's eight anonymous hits have a zero named deficit to tolerance.

On Joint's 34 anonymous graph errors the sum of deficits between the original winner and the best target-compatible layout was 1,593.145 nats. The target can gain relative to the original winner. Reoptimizing can then give a competing layout an additional advantage. The final deficit is the initial deficit minus the first change plus the second.

| Arm | Target gain vs original | Reoptimization gain | Final deficit | Target beats original | Still behind original |
|---|---:|---:|---:|---:|---:|
| Mean | 170.615 | 20.973 | 1,443.503 | 1 | 33 |
| Shift | 54.191 | 3.588 | 1,542.542 | 0 | 34 |
| Aligned | 105.562 | 18.628 | 1,506.211 | 1 | 33 |

The scores are sums in nats, rounded independently. No target tied the original winner in these rows. Neither of the two wins was overtaken by another layout. With Aligned, the deficit narrowed on 20 of 34 against Joint, on 17 against Shift and on 16 against both. The registered decision required at least 18 against both. On the nested 11 external misses, seven narrowed against both and none won. Even providing the named graph recovers only 18 signed orders and no full commands on the 34. This last comparison keeps the existing tie choice, so it is not an upper bound on command recovery.

We stop this variant. It improves the relative score too rarely to justify training against rivals with these factors. For subsequent work, note that no degree-only factor can distinguish two layouts with identical panel degrees but different partners or cyclic order. This invariance holds at any score scale. The experiment does not measure how often an alternative scoring method would choose the right partner.

[Totals](../reports/degree_gap_totals.csv) · [Paired changes](../reports/degree_gap_paired.csv) · [Implementation](../experiments/structure/degree_forest_gap.py)

Using the definitions in [Replay](#replay), run the first eight eligible cases and then the complete cohort. For independent verification use `--full --published`. The complete receipt is `1b52771fb8049a4fe4ed860e4bb92d6358edaa6ee23be1f622f2e69bb5e9ca81`.

```bash
for phase in "" "--full"; do
  run degree_forest_gap "${draw[@]}" "$REFS" "$(receipt grade_degree_forest)" $phase
done
```
