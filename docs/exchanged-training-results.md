# Can legal exchanges teach a new sewing graph?

[Protocol](exchanged-training.md) · [Training](../experiments/structure/exchanged_training.py) · [Generation and grading](../experiments/structure/evaluate_exchange.py) · [Aggregate counts](../reports/exchanged_counts.csv) · [Paired changes](../reports/exchanged_pairs.csv) · [Coverage](../reports/exchanged_reach.csv)

## What was exchanged

Two training patterns may disagree on which slots are present, which boundary edges are occupied, and which partners they meet. For every changed edge-coverage equation the two decisions whose changes cancel must move together. We connected such decisions and swapped an entire connected component in both directions. We retained a pair only when **both** resulting plans compiled within budget and both named panel graphs were absent from the original catalog. The construction preserves the number of occurrences of every local typed label. It does not guarantee that the assembled garment has meaningful dimensions or that the corresponding visual change is additive.

Out of 10,000 training designs we found 2,036 disjoint pairs. Each exchanged row changed 17.83 local decisions on average. The 4,072 synthetic rows produced 2,720 distinct named graph vectors. A named vector records panel presence and pair multiplicity. Equivalent graphs can have different names. These vectors are additional to the 2,357 original training vectors.

Transport estimated the visual change from a centered ridge regression on training graph indicators. The root mean square change over standardized image channels of the edited rows was 0.427. Static retained the original features and Permuted used the same displacement with channels shuffled. Each fit used the same rows and label exchanges in six of 18 epochs, replacing those examples. We kept 180,000 training presentations and the same optimizer schedule per fit. All test inputs were unmodified. There were no renders of the synthetic combinations.

## Graph gains occur on familiar designs

![Panel graphs recovered in three disjoint exposure groups](../paper/exchange_results.svg)

Each model returned a valid structural plan for every image. The denominators below stay fixed. Novel means the panel multigraph was absent from the 10,000 real training designs after allowing panel renaming. The 42 novel cases are included in the 111 unfamiliar discrete contours. Full requires the signed sewn order, all types, all directions and numbers within 3 mm under a single correspondence.

| Group | Model | Counts | Graph | Signed order | Exact contour | Directions | Full |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Original | 319 | 308 | 296 | 180 | 199 | 113 |
| | Transport | 336 | 325 | 312 | 189 | 204 | 114 |
| | Static | 330 | 319 | 307 | 188 | 209 | 117 |
| | Permuted | 333 | 323 | 308 | 186 | 201 | 113 |
| Unfamiliar 111 | Original | 34 | 29 | 24 | 5 | 7 | 2 |
| | Transport | 39 | 34 | 28 | 7 | 9 | 3 |
| | Static | 37 | 34 | 27 | 8 | 11 | 3 |
| | Permuted | 36 | 32 | 25 | 6 | 6 | 3 |
| Novel 42 | Original | 6 | 5 | 4 | 3 | 0 | 0 |
| | Transport | 5 | 3 | 2 | 2 | 0 | 0 |
| | Static | 6 | 5 | 3 | 3 | 0 | 0 |
| | Permuted | 7 | 6 | 4 | 3 | 0 | 0 |

Transport gained 27 and lost 10 graph hits against Original, +3.4 percentage points (95% interval +0.99 to +5.98 from 10,000 resamples of 325 contour groups). The corresponding comparison against Permuted was +0.4 points (−1.88 to +2.81), and against Static +1.2 (−1.61 to +4.08). All are single-seed development estimates. This leaves the specific contribution of the visual feature shift unresolved. At the complete program endpoint, Transport gained four designs over Original and lost three.

Of the 42 novel targets, four had their exact named graph in the exchanged rows. Five had a graph match allowing renamed panels. On those five, Original and Transport both matched two. Among the remaining 37, the scores were three for Original, one for Transport, four for Static and four for Permuted. The 17 extra Transport hits overall split into +19 on the 458 familiar graphs and −2 on novel graphs. Transport's 39 novel misses included 37 with wrong counts and two with incompatible links despite correct counts. Even selecting the best of all four proposals by reference for each metric separately could cover just eight graphs, five signed orders and zero full directed programs on these 42. The [repeat criterion](../reports/exchanged_gate.csv) failed.

## What the feature map predicts

The [diagnostic](exchange-displacements.md) asks whether the estimated change in visual features aligns with the difference of two real development images, given both graphs. For each anchor we compared every tie at the smallest positive named graph distance within a specified group. We averaged within anchors before averaging across them. Pairs are directed and can recur in reverse. Relative error is squared feature error divided by squared observed change. Predicting no change gives one.

| Novel anchors | Eligible / 42 | Directed pairs | Positive | Mean cosine | Relative error |
|---|---:|---:|---:|---:|---:|
| Any different named graph | 42 | 60 | 82.1% | 0.198 | 0.952 |
| Same panel set | 9 | 12 | 66.7% | 0.023 | 1.015 |
| Same counts | 17 | 19 | 100% | 0.361 | 0.863 |
| Same counts, permuted channels | 17 | 19 | 61.8% | 0.009 | 1.180 |
| Same counts, shifted images | 17 | 19 | 61.8% | 0.081 | 1.079 |

Only one novel anchor in the same-count group had any closest pair differing in just one balanced component of supported fine choices. The positive dot products pass the [direction screen](../reports/editdelta_gate.csv) for using the map in future experiments. They provide little evidence about isolated edits or the choice of partners on a given set of panels. Comparing two true graphs with their own images is easier than selecting the right graph from a wrong model prediction. A useful next test would score actual competing plans against the query image. The current training recipe does not qualify for further seeds or geometry evaluation. [Detailed results](../reports/editdelta_scores.csv) · [Code](../experiments/structure/exchange_displacements.py)

## Reproduction

Use the existing six-argument array and CPU environment in [the server instructions](heldout-choice-replay.md#commands-on-the-research-server) with the [Typed and recurring archives](recurring-structures-results.md). Keep these files private. For a fresh experiment use a prepared research workspace without the new output directories. Run each stage first with `--first`, then without it. For rechecking archived outcomes run

```bash
s=experiments/structure
"${cpu[@]}" "$s/exchanged_training.py" "${args[@]}" --first
"${cpu[@]}" "$s/exchanged_training.py" "${args[@]}"
"${cpu[@]}" "$s/evaluate_exchange.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_exchange.py" "${args[@]}" grade --refs "$refs" --published
"${cpu[@]}" "$s/exchange_displacements.py" "${args[@]}" "$refs" --published
```

With existing fits the training stage repeats the unmodified pilot, rebuilds the exchanges, checks the feature map and verifies the model receipts. The blind executor uses the saved Typed baseline and recomputes the three new fits' outputs. The grader verifies the baseline scores and matched target IDs. Only the final two commands have access to the validation declarations.
