# S452. Can summing over feasible drawings correct a stitch count?

[Protocol](cover-count-marginals.md) · [Inference](../experiments/structure/cover_count_marginals.py) · [Summation](../experiments/structure/cover_sum.py) · [Independent check](../experiments/structure/grade_cover_count_marginals.py)

## What is being summed?

Each image has its own set of named panels, predicted by Height. Conditional on this set, a plan chooses one active boundary mask per panel and one bundle per pair, possibly empty. The score is the sum of the original logits after pooling the instruction alternatives. An external bundle uses one position on each of two panels for every stitch. A loop uses two positions on one panel. Every sewn position must be covered exactly once. The weight of a plan is the exponential of its score.

We build a table for each panel. A row describes the occupied positions assigned to each neighbor. To construct a row, choose the first required position still uncovered, try each incident bundle footprint containing it and recurse on the remaining positions. Choosing the next position deterministically visits each allocation once. An unused neighbor contributes its empty choice. The loop and panel variables are internal to the panel table.

Each external pair has a second table indexed by its two footprints. This table keeps both ends of the same bundle together. Options that agree on the exposed positions still contribute separately to the weight. We discard rows with no supporting entry at the other end, then join tables on shared indices. On each join, sum the weights of rows with identical remaining indices. Disconnected components multiply. Each complete assignment has exactly one matching row at every panel and pair, so the final scalar is the partition function on this roster. The size and live-address limits are checked by upper bounds before summing. We also require a positive lower bound on sewn positions.

Differentiating the log partition function with respect to an option score yields its probability. We implement this with a reverse pass that distributes mass in proportion to the weights of a row's alternatives. Summing probabilities within a count gives the probability of that multiplicity for that named pair. A second pass maximizes the sum of selected count probabilities under the same coverage equations. It breaks ties by the original score and keeps Height for differences within numerical tolerance. This decision minimizes expected count errors under the assumed distribution. It does not directly maximize the probability of the entire anonymous graph.

**Checks.** A small example has ten legal assignments, with a loop, parallel stitches, alternate masks, an excluded panel and independent components. Another has 26 assignments around a three-panel cycle. Tests compare against explicit enumeration, including the reverse pass and finite differences. On every solved development case we also checked that maximizing the original score recovers the archived optimum value. Exact summation here means no truncation of the discrete support on completed cases, subject to floating point precision. An incomplete computation is recorded as a rejection.

## Recovery and resource limits

[Scores](../reports/cover_count_scores.csv) · [Paired effects](../reports/cover_count_pairs.csv) · [Resource counts](../reports/cover_count_sizes.csv) · [Decision](../reports/cover_count_gate.csv)

Cover uses all compatible realizations on the predicted panel set. Local uses the independent bundle probabilities before checking compatibility. Shift uses Cover probabilities from the next image on the same predicted panel set. Every rule must output a legal layout and uses the original image to break ties and generate the operations. The same computation limits apply to all three.

| Development subset | Total | Completed | Height graph | Cover graph | Local graph | Shift graph | Height graph on completed cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| All |500|418|331|295|285|82|295|
| Unfamiliar contour |111|71|38|26|22|0|26|
| Unfamiliar multigraph |42|24|8|5|3|0|5|
| Common count misses |26|16|0|0|0|0|0|

Seventeen cases exceeded the local enumeration cap and 65 the contraction limits. The cap affected 18 of the 42 unfamiliar multigraphs. We retained the failures in the denominator. Cover gained zero and lost 36 graph matches against Height on 500. The paired difference was −7.2 percentage points with a 95% interval of −10.60 to −4.47 points across 325 contour groups. All 36 losses were rejections. On the completed cases the same designs passed the graph check. Both policies returned 288 correct signed orders and 75 correct named programs on those 418. **Do not advance Cover.**

## Why did so few decisions change?

Of 418 completed cases, [338 assigned more than half the weight](../reports/cover_count_concentration.csv) to Height's entire structural plan. Every one of its counts then also has probability above one half. In 78 more, each selected pair count separately had majority mass. On all 416, no change of counts can improve expected pairwise accuracy. Height wins any tie between plans that have the same counts. The remaining two both changed. Of the 416 with a majority for every count, 121 failed graph recovery and 56 failed even with exactly the correct named panel set.

[Per-pair analysis](../reports/cover_count_errors.csv) partitions errors using the panel names shared by the model and the reference, including self stitches and missing links between shared panels. Among 279 erroneous counts on such pairs, Cover gave the true count more weight than the current count once. It fixed that one error and introduced one elsewhere. Local favored the true count on 58 pairs, ultimately correcting 49 errors while introducing 70. It changed 58 designs, a distinct unit from the 58 pairwise preferences. The separate [locked-count experiment](retained-count-witnesses-results.md) asks how many corrections are representable in the address vocabulary. No continuous coordinates or assembly checks enter these results.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction) on one CPU thread with the same private inputs. Predictions are sealed before grading. The complete replays check the tables and every case file.

```bash
DRAW=bd7f0f7fb007512d9c33143d68148ef941feddca668b4b4454cac3e4b051d426
GRADE=52f3186c4a20b936593228c69e53e373ed3f5d91956a096a2b17e8a49050d6bd
run_stage experiments.structure.cover_count_marginals "${inputs[@]}"
run_stage experiments.structure.grade_cover_count_marginals "$ROOT" "$PAIRED" "$REFS" "$DRAW"
python -B -m experiments.structure.explain_cover_count_marginals "$ROOT" "$GRADE"
python -B -m experiments.structure.explain_cover_count_marginals "$ROOT" "$GRADE" --full --published
python -B -m pytest -q -p no:cacheprovider tests/test_cover_sum.py tests/test_grade_cover_count_marginals.py tests/test_cover_count_tables.py
```

The protocol was frozen at fcaa99d4. The first computational pilot at 1cd2d05e hit the join limit on one case. The final a6bff111 kernel prunes unsupported rows and prioritizes joins by estimated output width and join work, under the same caps. Grading used 99a79b6a and the concentration analysis used d176dd6a.
