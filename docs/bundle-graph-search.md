# How many distinct sewing graphs can four plans cover?

The [Joint model](boundary-bundles.md) recovered 134 exact contour graphs on 388 development images, including two of the 34 new panel multigraphs. In 32 of the 34 cases the required local masks and link groups were available. We ask whether competing subdivisions of the same structure consume a limited search budget. This is a development study. Both the optional panel slots and the local vocabulary come from training.

## Frozen plan before scoring

Start from the exact stored Joint solution. Retain its scores, feasibility constraints and local vocabulary. Produce up to four candidates per design and search mode. Rejections or search limits stay in the denominator. Both modes solve up to three further discrete optimization problems, though solve times can differ. Enumeration removes choices exceeding a trial total cost threshold. Costs are nonnegative after subtracting each logit from its group maximum. A feasible optimum below the threshold therefore cannot be improved by any discarded option. Expand the threshold if that check fails.

* Ordinary excludes exactly the previously selected option vectors.
* Graphs excludes every option vector with the same presence bit per named panel and stitch count per named pair as any previous candidate. Changing orientation, contour subdivision or occupied addresses alone cannot satisfy this exclusion. Different named alternatives can still be isomorphic anonymously.

For each earlier candidate, sum the selected indicators of its equivalence classes over all groups. Require this sum to be strictly smaller than the number of groups. Exclusivity within each group makes this a single linear inequality. Every new drawing must still use each selected sewing address once.

**Primary diagnostic.** Compare coverage of the correct anonymous incidence graph among four Graphs and four Ordinary proposals, reporting the 34 unfamiliar graphs separately. Check exact oriented contour graphs and intermediate stages as well. A hit among the proposals is an upper bound with target access. The practical test is whether selection improves incidence over Joint and preserves exact matches. Report changes in both directions. Rank and score all 388 designs, the 76 unseen structures and the 34 unfamiliar panel graphs.

**Single-model selection.** For each candidate sum the log probabilities of its named presence and pair-count decisions. Each such probability sums the softmax probabilities of matching fine options in that group. Break ties by the original joint score and list order. This is a product of local marginals. It does not integrate over globally feasible configurations.

**Additional ranking models.** Compare two matched anonymous sequence networks, trained on measured lengths or on construction declarations. Both use exactly the same candidate actions. Score all actions including the end token using the unmasked training likelihood. The main additional score adds the log likelihood ratio for the current image versus the arithmetic mean likelihood on eight fixed training images to the original Joint logits. This tests whether image-specific evidence helps select rare combinations without counting common sequences twice. We choose the same eight images by seed 1215 before opening scores. A control adds the unadjusted sequence log likelihood. Ranking costs an extra model and extra forward passes. Its scores never use a reference pattern. The effect of procedural supervision can enter through shared training features. No predicted instruction is executed during ranking.

If proposal coverage improves but selected incidence or exact coverage stalls, address selection or continuous drawing evidence next. If both improve, send selected plans through the same contour predictor and compare independent verification with the original Joint results. A change confined to named rosters is insufficient. Keep the 2,000-image reserved comparison unchanged.

## Drawing check fixed before the full run

Render each distinct fine plan once per image with the frozen Program edge-message decoder. Require the original drawing and the three original instruction strings to replay exactly. For an additional selection test, rank candidates by the fraction of their own requests already within 3 mm on the unsolved drawing, breaking ties by proposal order. Compute this separately for predicted instructions, equality and the anonymous training lookup. An invalid drawing ranks below any valid one. Freeze these choices before using any held-out declaration.

For the selected drawing, report complete initial correspondence, independent verification after solving and the joint endpoint requiring correct instructions and satisfaction of the issued requests as well. Repeat with the other instruction sources on that same drawing. Reference matches can rule out a complete outcome early, but cannot change a selected plan or a solver request. Keep all designs in the denominators. Replay the original solver checks on the first eight, then reuse the sealed original outcomes. A per-metric maximum over a pool can use a different plan for each endpoint. This test does not measure partial T2, average contour fidelity or library-free generation.

Run the following stages with the same private roots as the [boundary experiments](boundary-bundles.md). Use ranks 113–120 first by adding `--first` to each line, then repeat without that flag for ranks 113–500. Keep the protocol, per-image archives and completion digests on the server.

```bash
roots=("$features" "$data" "$serial" "$plain")
python scripts/propose_bundle_graphs.py "${roots[@]}" "$root" "$search/blind"
python scripts/rank_bundle_graphs.py "${roots[@]}" "$search"
python scripts/grade_bundle_graphs.py "$paired" "$refs" "$root" "$search"
python scripts/draw_graph_candidates.py "${roots[@]}" "$paired" "$root" "$search"
python scripts/check_graph_candidates.py "$paired" "$refs" "$root" "$search"
```

## Where the four proposals help

![Connection and boundary recovery at equal proposal budgets](../paper/bundle_graph_search.svg)

Both searches produced four feasible plans for every image without reaching the node limit. Summing the number of distinct anonymous multigraphs within each image gives 599 ordinary and 1,240 diverse graphs out of 1,552 proposals per arm. The latter still contains anonymous duplicates because the exclusion operates on named slots.

| Selection | Connections / 388 | Exact / 388 | New connections / 34 | New exact / 34 |
| --- | ---: | ---: | ---: | ---: |
| First proposal | 242 | 134 | 3 | 2 |
| Ordinary pool, reference query | 267 | 179 | 5 | 2 |
| Diverse pool, reference query | 291 | 160 | 11 | 3 |
| Diverse, local mass | 233 | 133 | 2 | 2 |
| Diverse, Geometry contrast | 240 | 132 | 4 | 2 |
| Diverse, Program contrast | 225 | 123 | 3 | 1 |
| Diverse, Geometry likelihood | 240 | 135 | 3 | 1 |
| Diverse, Program likelihood | 243 | 137 | 3 | 1 |

The diverse pool gained 24 and lost zero panel-graph matches relative to ordinary enumeration. Its paired difference was +6.19 percentage points (95% design bootstrap interval +3.87 to +8.76). Requiring the exact oriented cyclic boundaries reversed this outcome. The pool gained nine and lost 28 (−4.90 points, interval −7.99 to −2.06). Distinct panel graphs cost opportunities to vary the boundary of a promising graph. Among 34 new graphs, the reference query gained six connections and one exact boundary. This subset tests unseen combinations of known parts.

When choosing one plan, the unadjusted Program likelihood in the diverse pool gained eight connections and lost seven versus the first proposal. For exact matches it gained five and lost two. Both intervals include zero. Program contrast lost 25 connections and gained eight. Keep the first proposal as the default. The next question is whether drawing evidence can discriminate correct alternatives, including different subdivisions of a single connection graph. Avoid enforcing maximum panel diversity unconditionally.

These are paired development comparisons. Intervals use 10,000 resamples of images. Exact test probabilities in the files are rounded to millionths and comparisons are exploratory. [Counts](../reports/bundles_graph_search_scores.csv) · [Changes in both directions](../reports/bundles_graph_search_pairs.csv) · [Pool sizes](../reports/bundles_graph_search_diversity.csv)

## Drawing and execution results

| Choice | Complete correspondence | Exact and complete | Full instruction recovery | Verified | Joint success |
|---|---:|---:|---:|---:|---:|
| First proposal | 146 | 92 | 59 | 49 | 44 |
| Ordinary, best per endpoint with references | 170 | 121 | 71 | 59 | 51 |
| Diverse, best per endpoint with references | 161 | 101 | 63 | 52 | 47 |
| Ordinary, best initial Program fit | 140 | 75 | 57 | 41 | 38 |
| Diverse, best initial Program fit | 116 | 68 | 50 | 41 | 37 |
| Ordinary, Geometry contrast | 151 | 91 | 61 | 49 | 46 |
| Diverse, Geometry contrast | 149 | 92 | 60 | 51 | 46 |

All rows execute Program predictions on 388 images. More panel graphs did not yield more usable drawings. In the 34 unfamiliar panel graphs, even allowing the reference to pick among all four candidates in either pool produced zero complete correspondences. Among 76 unfamiliar structures, both pools covered only one verified design, already recovered by the first proposal. A selector cannot solve this coverage failure.

Favoring designs whose own instructions are easiest to satisfy initially lost 12 previously verified designs and gained four in the ordinary pool. In the diverse pool it lost ten and gained two. Independent verification includes correspondence to the design intent, which this selection score ignores. We therefore retain the first proposal. See the [full three-policy counts](../reports/bundles_graph_check_scores.csv), [Program differences](../reports/bundles_graph_check_pairs.csv) and [draft-based alternatives](draft-agreement.md).
