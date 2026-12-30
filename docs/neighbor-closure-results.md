# S394–395. Local combinations make more target graphs possible than the image model selects

On the 42 unfamiliar multigraphs, taking whole count triples from Joint or its 16 training neighbors had a [ceiling of ten](contact-votes-results.md). With the same inputs the local menu admitted **21** correct graphs. When we removed access to the target and let our local score choose, it recovered **seven**. Original Joint recovered eight.

## What is in the menu?

The [feasibility test](neighbor-closure.md) grants the correct graph to the optimizer. Each slot chooses one option offered at that slot by Joint or one of the 16 training images. A mask declares sewn positions around one panel. A bundle assigns all stitches between two panel slots, possibly the same slot. The two sets of choices must consume every declared position once. Choosing to omit a panel or bundle also needs support. In the rotated control, Joint stays on the original image and the 16 training sources come from the development image 250 positions away.

For each training source j introduce a binary switch hⱼ. Give Joint cost zero. For every option o other than Joint's at its slot, constrain its selection indicator to be at most the sum of hⱼ over sources offering o. Minimize the number of enabled sources over legal assignments with the required structural match. A source used at many slots costs one. This allows multiple overlapping source layouts to contribute different choices. It extends the [earlier switch search](port-reach-results.md) to the full product of the current menus. The reader, retrieval and metric conditions also differ across the studies.

For signed order each reference panel must map to one selected mask under one cyclic rotation of its occupied addresses. All its incident bundles must agree with that rotation. A reflection, an independent rotation per link, or a wrong flip can invalidate the witness. The exact discrete contour also preserves free edge subdivision. Neither match tests the shape of a curve. We recompile every witness and check it independently of the constraints used to find it.

| Required match on 42 | Joint | Minimum 1 source | Minimum 2 | Minimum 3 or more | Total possible | Rotated total |
|---|---:|---:|---:|---:|---:|---:|
| Three counts |8|6|10|8|32|11|
| Anonymous multigraph |8|3|8|2|21|9|
| Signed order |7|4|6|2|19|8|
| Exact discrete contour |4|4|2|4|14|5|

Each row is a separate optimum. No search reached the node limit. For multigraphs the matched menus gained 12 and lost none relative to rotated retrieval. Of the 13 additional graphs over Joint, ten required at least two training sources. Among the 13 targets with count triples absent from training, nine could recover the triple and two could recover the exact discrete contour. None of these 13 had the correct triple available under rotated retrieval. Among the 14 unfamiliar external graphs, six multigraphs and five signed orders were possible with matched menus, compared with three and two in the control.

[Source minima](../reports/neighbor_closure.csv) · [Paired changes](../reports/neighbor_closure_pairs.csv) · [Binding and optimization](../experiments/structure/source_cover.py)

## What does the image score select?

The [autonomous comparison](local-option-lift.md) keeps the correct image's local menu in both arms. Only the additional scores change. Let p be each structural option's smoothed training frequency within its slot and q its fraction among 16 neighbors. We add the natural log of min(2, (1 + q/p)/2) to that option's pooled score. Shift takes q from the displaced image's neighbors. Joint already maximizes the unadjusted score on a superset of the menu. Restriction alone cannot increase that score. Commands for the selected options still come from the input image.

| On 500 | Changed plans | Graph | Signed order | Exact contour | Type and donor | Full program |
|---|---:|---:|---:|---:|---:|---:|
| Joint |0|347|336|211|209|117|
| Shift |49|341|331|212|209|117|
| Local |87|347|336|210|208|117|

Local gained seven graphs and lost seven relative to Joint. For signed order it also gained seven and lost seven (95% contour bootstrap interval −1.49 to +1.50 percentage points). One complete program gain offset one loss. All 500 plans in each arm were legal. Across the 87 changes, 19 could not be assembled from Joint plus a single retrieved training layout. Five of those 19 recovered the correct multigraph and three the signed order.

On 42 unfamiliar graphs Local gained one graph and lost two, leaving seven. It also gained one signed order and lost two, leaving six. Shift retained totals of eight and seven. Both recovered zero complete programs. On 14 unfamiliar external graphs Local lost one of Joint's three successes and gained none. On 111 unfamiliar contours Local recovered three complete programs against Joint's four. We retained Joint. The diagnostic establishes feasibility in the learned vocabulary. It does not establish autonomous recovery of those structures or improve continuous drawing.

[Scores](../reports/option_lift_scores.csv) · [Menu changes](../reports/option_lift_edits.csv) · [Paired intervals](../reports/option_lift_pairs.csv) · [Gate](../reports/option_lift_gate.csv) · [Prediction](../experiments/structure/predict_option_lift.py) · [Grading](../experiments/structure/grade_option_lift.py)

## Reproduction

Use the private archives and draw array from [S393](contact-votes-results.md#evidence-and-replay) and the same single-thread environment. The local solver reads no development reference file. The feasibility audit runs on the eligible 42 cases embedded in the frozen 500-row split. The primary autonomous comparison scores all 500 after sealing. Use `--full --published` to replay each sealed stage.

```bash
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.neighbor_closure "${draw[@]}" "$REFS" $phase
done
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.predict_option_lift "${draw[@]}" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_option_lift "$ROOT" "$PAIRED" "$REFS" "$DATA" "$(receipt local_option_lift)" $phase
done
```

| Stage | Full SHA-256 |
|---|---|
| Feasibility | `3ca84ec6ffa27264f589310d2a1c705ef6b3b1edca65058abf175ccf27d84764` |
| Prediction | `f575d8b05af4b2713e7284ec6d4997bf7e35b58f097ed9c7f6fa2284bbd8fea3` |
| Grading | `360d09d9157c1974c9f65c00b0f41a3ddcb6f4e9a7a06998cf0223a34e4d54dc` |
