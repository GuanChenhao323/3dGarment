# Joint predictions of panel degree and boundary subdivision

[Training protocol](panel-hierarchy.md) · [Score exchange](panel-score-exchange.md) · [Training code](../scripts/train_panel_hierarchy.py) · [Blind prediction](../scripts/plan_panel_hierarchy.py) · [Independent grading](../scripts/grade_panel_hierarchy.py)

## What can the model infer without a supplied panel set?

The [target-assisted diagnostic](factor-crossings-results.md) recovered 41 of 42 training-novel panel graphs given the desired panel identities and their degrees. Here the model has to predict every panel, its sewn positions and all stitch partners from the image alone. The representation uses named slots and masks observed during training. A mask is a binary sequence, one entry per edge. Its sum is the degree, counting both ends of a dart, and its length is the subdivision size. Absence is distinct from a zero-degree panel.

We tested a conditional model of a mask M. For a present panel with degree D and size S, Degree assigns probability

$$
p(M|x) = p(\mathrm{present}|x)\,p(D|\mathrm{present},x)\,p(S|D,x)\,p(M|D,S,x).
$$

The last two factors are conditional on presence as well. Size reverses D and S. Random shuffles the nonempty leaves within each Degree tree, preserving branch sizes but changing class frequencies. Flat is the original Vertical model, which predicts a single category for each mask including absence. We checked its logits exactly. A branching node with b children uses b−1 independent scores. Summing over the tree needs one fewer score than there are masks including absence. This keeps the same number of trainable parameters as Flat, with one inactive output for each panel. All models have 1,217,066 parameters. Each learned from the same 10,000 images and the same 18 epochs of paired original and recombined examples. The same exact-cover solver chooses entire masks and stitch bundles jointly. No partial decision is fixed in advance.

## Image-only selection

| Model | Both counts | Panel graph | Signed order | Exact contour | Graph / 42 novel | Exact / 42 novel | Exact / 111 unseen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 337 | 328 | 316 | 189 | 6 | 2 | 6 |
| Degree | 330 | 320 | 309 | 187 | 9 | 3 | 7 |
| Size | 331 | 325 | 311 | 187 | 2 | 1 | 7 |
| Random | 338 | 328 | 315 | 185 | 7 | 3 | 7 |

All 500 plans compiled in every arm. On the 42 inputs with unseen panel multigraphs, Degree gained three and lost none against Flat, and gained two and lost none against Random. On the full development set, Degree gained 17 graphs and lost 25 against Flat. It gained 12 and lost 20 against Random. Both net differences were −1.6 percentage points. The paired 95% intervals from 10,000 resamples of 325 signed-contour clusters were −4.18 to +0.83 and −3.76 to +0.41 points, respectively. The [screen](../reports/panel_tree_decision.csv) required three net novel gains over each control and no decline in full-set structural outcomes. Neither order qualified for drawing.

[Scores](../reports/panel_tree_scores.csv) · [Paired changes](../reports/panel_tree_pairs.csv) · [Local changes after solving](../reports/panel_tree_flow.csv)

## Was each panel's degree easier to recognize?

For this diagnostic only, we ask the scorer to look at the true named panels, ignoring each slot's absence option. Sum the predicted probability of all masks with the same degree, then take the most probable degree separately at each slot. Flat got every present slot right on 316/500 images, Degree on 295. With the model's own panel set and a joint solve, the corresponding counts were 313 and 308. These two columns have different information and cannot be subtracted to isolate the value of optimization.

On novel graphs the local diagnostic was four of 42 for both methods. One design gained complete local degree prediction and one lost it. On the new locally correct design, the optimizer chose the right panel set but changed at least one degree. None of the three new graph hits can be explained by a newly correct complete set of local degree modes surviving selection. Both panel and link scores can change when the training objective changes.

## Which scores were sufficient to change a graph?

![Paired changes with an attribution of changed outcomes to panel or link scores](../paper/panel_hierarchy.svg)

We swapped the entire family of panel scores or the entire family of pair scores, including all absence choices. Both sets of scores affected the same feasible set and the optimizer made a fresh joint selection on every image. Each hybrid uses two trained predictors on the same cached features. A match here means that the predicted anonymous multigraph agrees with the target, regardless of the generated coordinates or the exact named solution.

| Panel source | Pair source | Graph / 500 | Signed order / 500 | Exact / 500 | Graph / 42 novel |
|---|---|---:|---:|---:|---:|
| Degree | Flat | 331 | 316 | 189 | 7 |
| Flat | Degree | 326 | 314 | 190 | 7 |
| Random | Flat | 329 | 314 | 186 | 7 |
| Flat | Random | 329 | 316 | 190 | 6 |

Of the three new graph hits on novel inputs, two required changing both families among the four Flat and Degree combinations. On the third input either replacement alone sufficed. Each hybrid retained only that same hit. Across all 500 images, changing both families was necessary in seven of the 17 gains and 13 of the 25 losses. The mixed choices can also change designs on which the two original models agree. For example, Degree panels with Flat links gained nine and lost six relative to Flat, a net +0.6 percentage points with a paired cluster interval from −0.82 to +2.08. Against Random panels with the same links, the gains and losses were 11 and nine. The two models each hit seven of 42 novel graphs.

The [predefined decision](../reports/panel_exchange_decision.csv) stops this branch. A large conditional improvement given per-panel degrees does not establish that a degree-first classifier can identify those counts. The small gain on unseen incidence depended on interacting scores, and these same interactions also cost matches elsewhere. We did not use this development set to select a model for each image. No resulting coordinate, cutting or assembly gain is claimed.

[Crossed plans](../reports/panel_exchange_scores.csv) · [Paired effects](../reports/panel_exchange_pairs.csv) · [Change attribution](../reports/panel_exchange_flips.csv)

## Replay

Start from the [private paths and single-thread settings](typed-links-results.md#replay) and the [original regional fits](interface-results.md) through the reference grade of Vertical. The fitting script also verifies the original 128-row donor archive. Use the following first five commands after the environment setup only for a fresh run. Plan generation and grading have separate inputs. Existing archives can be rechecked using the last three commands.

```bash
export CUDA_VISIBLE_DEVICES=""
tower="$v/features"
twice scripts/train_panel_hierarchy.py "${d[@]}" "$paired" "$tower" "$star"
twice scripts/plan_panel_hierarchy.py "$f/features" "$tower" "$star"
twice scripts/grade_panel_hierarchy.py "$star" "$paired" "$refs"
twice scripts/exchange_panel_scores.py "$star"
twice scripts/grade_panel_exchange.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_panel_hierarchy.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/grade_panel_exchange.py "$star" "$paired" "$refs" --published
"$py" -B scripts/plot_panel_hierarchy.py
```

The [daily log](../reports/daily/2026-12-18.md) records the first and full receipts. The published checks replay the reported choices and scores and compare results against the sealed files and public aggregates. They do not rerun the training or certify a global optimum independently of the solver. All per-design records, image features and checkpoints remain on the research server.
