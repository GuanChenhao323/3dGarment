# Structural effects vary across fits while local instruction gains recur

The [first fit](typed-links-results.md) missed 17 more panel multigraphs under Typed than Marginal. We chose this [initialization check](typed-repeat.md) after seeing that result. The two added fits vary initialization and dropout only. The original 128-design pilot reproduced every weight and training loss for each of the three arms. Training images, within-option permutation, supervision counts, batch order, training schedule and solver settings stayed fixed. All nine fits returned valid plans for the same 500 images. Each row below is a separate fit on that same split.

| Seed | Typed graphs | Marginal graphs | Shuffled graphs | Typed gains / losses vs Marginal | Typed signed contours | Marginal signed contours |
|---|---:|---:|---:|---:|---:|---:|
| 1212 |308|325|314|14 / 31|180|179|
| 1214 |315|320|310|18 / 23|187|191|
| 1215 |313|312|312|29 / 28|188|171|

The sign changed in the last fit. We averaged the paired differences for each image over all three fits. The mean difference in graph accuracy against Marginal was −1.40 percentage points (95% paired design interval −3.07 to +0.27, 325-graph interval −3.15 to +0.30). Against Shuffled it was 0.00 points (−1.40 to +1.47, graph −1.51 to +1.52). The mean signed contour difference against Marginal was +0.93 points (−0.60 to +2.47). We found no consistent structural advantage or penalty. These intervals condition on the selected fits. There are still only 500 designs, and three seeds cannot characterize all training variability.

The first failed count check accounts for 29 of the 31 original graph losses, 22 of 23 in the second fit and 26 of 28 in the third. It also accounts for 13 of 14, 18 of 18 and 29 of 29 gains. We checked panel count first and stitch count next. A remaining partner difference includes any multigraph error at the correct counts. Multiple structural defects may coexist on one design. On the 42 novel graphs Typed recovered 5, 6 and 5, against 8, 3 and 4 under Marginal. Their mean difference was +0.79 points (−5.56 to +8.73).

## Same generated addresses within each fit

For the exact same Typed pairs in each row, compare predicted operation vectors with the most frequent training vector of the selected bundle. Matching here uses panel names and edge indices. The number of matched addresses varies across fits. The numbers in the last two columns require complete reference coverage.

| Seed | Matching addresses | Correct Typed instructions | Correct Mode instructions | Full programs Typed | Full programs Mode |
|---|---:|---:|---:|---:|---:|
|1212|9,695|8,146|7,931|72|66|
|1214|9,724|8,161|7,936|70|63|
|1215|9,811|8,226|8,030|69|65|

The local differences are +215, +225 and +196. The corresponding gains and losses in complete programs were 8 / 2, 8 / 1 and 6 / 2. None of the Typed readers recovered the entire program for a novel multigraph. Under the 111 unseen contours, the local differences remain positive but whole program counts are 0, 0 and 1 against 0, 0 and 2. The additional fits stop at instruction recovery. The [same-drawing projection](typed-transfer-results.md) evaluated seed 1212 alone, on independently assigned geometric matches from a different generator. It left an advantage over Mode unresolved.

**Decision.** Retain the conditional mode control. Keep the structural objective separate in the next comparison. The first fit overstated the evidence that joint supervision hurts topology. Count decisions are still the first obstacle on most changed graphs. Further work should test whether the image supports the proposed number of panels and seam endpoints before choosing a unique topology. Give both arms identical image access and candidate budgets. Require gains after drawing, matching and solving before advancing an approach.

[All outcomes](../reports/typed_repeat_scores.csv) · [Discordances by fit](../reports/typed_repeat_pairs.csv) · [Within-image means](../reports/typed_repeat_average.csv) · [Checks](../reports/typed_repeat_decision.csv). The obstruction columns in the paired file apply only to incidence. The other rows carry zeros there. Hidden indices in Marginal have no supervised operation meaning.

## Reproduction

Use the environment and twice function from [the first run](typed-links-results.md#replay). Keep its fit, pilot, generated plans and grades. The repeated fit checks original parameters and reproduces the same operation vocabulary. The repeated drawing process has no reference argument. Run those stages once in order for a new replay. The published check works on sealed grades.

```bash
twice scripts/repeat_typed_fit.py "${d[@]}" "$paired" "$star"
twice scripts/repeat_typed_draw.py "${d[@]}" "$star"
twice scripts/repeat_typed_grade.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/repeat_typed_grade.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B -m pytest -q -p no:cacheprovider tests/test_typed_links.py
```
