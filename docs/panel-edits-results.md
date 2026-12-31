# Can we fix the panel count while keeping the old stitches?

[Retained panels](panel-embedding.md) · [Panel cuts](panel-quotient.md) · [Counts](../reports/panel_embedding.csv) · [T2 intersections](../reports/panel_embedding_checks.csv) · [Cut results](../reports/panel_quotient.csv)

![Two ways of changing the panel count and the number of compatible assemblies](../paper/panel_edits.svg)

The [two 8B generators](paired8-results.md) each produced their own boundaries and pairs from the same 500 images. We examined the original parsed drawings before projection. Geometry had 26 rejections, 321 correct panel counts and 153 incorrect counts. Program had 32, 296 and 172 respectively. The upper bounds below apply only to count errors among parsed drawings. All totals retain every attempt. The 111 and 42 are nested development subsets. The 14 new external adjacencies in the CSV refer to edges between distinct panels within this cohort. They are unrelated to the external 112-image transfer study.

## S416. Adding or removing a panel

An undercount might be a missing pocket. If we attach a new panel without changing the seams between the others, the old assembly must be obtainable from the larger one by deleting panels and their incident stitches. For overcounts we exchange the two drawings. We make no demand on the removed part. No geometric assignment or edge capacity is required.

* Loose requires an injection of the smaller graph into the larger that preserves at least the multiplicity of every pair, including loops. Extra stitches between retained panels are allowed.
* Induced requires exact multiplicities between retained panels, including zeros.
* Signed also requires a common alignment of the remaining cyclic stitch orders and flips after deletion. Isolated panels stay visible. We allow panel permutation and rotation on every boundary.

The [solver](../experiments/structure/panel_embedding.py) branches on the panel with the fewest destinations. Before branching it filters candidates by loop multiplicity and the sorted multiplicities of adjacent panels. Each assignment restricts the domains of every other panel. For the signed check an accepted subset must reproduce the canonical signed sewing order. We independently verified successful subsets using a [second ring matcher](../scripts/audit_ordered_instructions.py) with neutral operations. [Exhaustive small instances](../tests/test_panel_embedding.py) checked each decision. All searches finished within 133 visits, below the 100,000 limit.

| Population | Generator | Too few | Too many | Wrong count | Loose | Induced | Signed |
|---|---|---:|---:|---:|---:|---:|---:|
| All 500 | Geometry |103|50|153|53|32|18|
| | Program |114|58|172|49|34|24|
| Unfamiliar contours 111 | Geometry |48|18|66|11|5|1|
| | Program |50|16|66|8|5|2|
| New graphs 42 | Geometry |22|6|28|4|1|0|
| | Program |24|6|30|2|1|1|

For Geometry the signed possibilities comprise nine additions and nine deletions. For Program there were 14 additions and ten deletions. On new graphs neither arm could fix an undercount this way. Program's one compatible example required deletion. Even disregarding order and allowing surplus retained stitches, 24 of 28 Geometry errors and 28 of 30 Program errors were impossible. The [criterion for attachment](../reports/panel_embedding_gate.csv) failed for both models.

The [earlier panel inventory study](occupancy-distance-results.md) counted panels that would be needed under arbitrary rewiring. Here even a newly invented panel is admissible, but the surviving assembly must be kept. Our [previous local removal test](panel-excision-results.md) allowed deleting up to two panels on each side. Here the entire smaller assembly must survive, without limiting how many additional pieces may be present.

Four of 80 raw Geometry T2 passes and 12 of 108 executed Program passes had the wrong number of panels. Three and four respectively were compatible with the signed edit. With training lookup, the corresponding count errors were eight of 109 and eleven of 104, with four and three compatible. These intersections concern the previously computed T2 outcome of the untouched pairings. No edit was applied in the T2 comparison.

For the separate slot planner, Joint had 81 count errors, of which 33 admitted the signed edit. On the 42 it had 18 count errors and one such opportunity. It differs in representation and training budget from the 8B models.

## S417 and S418. Splitting a panel or joining neighboring panels

Adding a pocket leaves the old seams in place. Cutting a bodice into pieces can redistribute the same seams among several panels. To check the second possibility, partition the larger assembly into connected groups, one for each panel of the smaller assembly. Remove stitches between distinct members of the same group. Keep self seams and require the multiplicity between each pair of groups to match the smaller assembly. A dart cannot become a seam between panels or vice versa. Stitch order, flip and geometry are unrestricted here. A compatible partition is only a necessary condition for this kind of construction change.

[S417](panel-quotient.md) first rejected mismatched component counts, mismatched self seam counts and insufficient stitches for the proposed cuts. It then [contracted adjacent pairs](../experiments/structure/panel_quotient.py) up to 20,000 distinct states per drawing. Every connected group can be reduced by such contractions. The [first search](../reports/panel_quotient.csv) found 18 witnesses across the three models and left 34 of 406 count errors unresolved, including 26 from the 8B models.

For [S418](panel-partitions.md) we [enumerated connected sets](../experiments/structure/panel_partitions.py) containing a fixed remaining panel. For each possible destination we checked self seams, stitches to assigned groups and the total to unassigned groups. Recursion assigned the next group. We compared the algorithm with [exhaustive assignments on small graphs](../tests/test_panel_partitions.py). We applied this second search to the 34 unfinished pairs and to the 18 original successes, allowing 500,000 expansions per pair. Both algorithms verify each positive on the original graph.

The [second search](../reports/panel_partitions.csv) reproduced all 18 positives. It excluded all 34 remaining pairs, using at most 2,910 expansions. The two algorithms count different kinds of states.

| Population | Model | Count errors | Signed attachment or deletion | Split or merge | Both | Either |
|---|---|---:|---:|---:|---:|---:|
| All 500 | Geometry |153|18|1|0|19|
| | Program |172|24|5|1|28|
| | Joint |81|33|12|9|36|
| Unfamiliar contours 111 | Geometry |66|1|0|0|1|
| | Program |66|2|0|0|2|
| | Joint |43|11|3|3|11|
| New graphs 42 | Geometry |28|0|0|0|0|
| | Program |30|1|0|0|1|
| | Joint |18|1|1|1|1|

The last column counts drawings for which at least one family works in isolation. We did not search for sequences mixing the families. In the 42 new graphs, a change of cuts alone cannot explain any 8B count error, even allowing arbitrary sewing order. The one compatible Program drawing can lose an extra panel. Across all 500 images, splitting or merging adds one candidate for Geometry and four for Program beyond attachment or deletion.

We required at least half of count errors on new graphs and a quarter overall in the same 8B arm before testing a generator of cuts. Even giving every unfinished pair a favorable answer [in S417](../reports/panel_quotient_gate.csv) would have left Geometry at most 4/28 and Program 3/30 on new graphs. The [final decision](../reports/panel_partitions_gate.csv) is unchanged. Future proposals should allow changes to the panel inventory and the partners of existing seams in the same step. These bounds use the answer to choose an edit. They do not measure autonomous repair or the physical validity of a different design.

## Reproduction

Use the same single-thread CPU settings, [private drawings and reference paths](occupancy-distance-results.md#reproduction) as the occupancy study. This requires its occupancy_distance archive and the Joint plans in boundary_energy_plans. Keep the two input sources separate. Joint supplies a discrete proposal and the 8B arms supply generated drawings. References are used for the retrospective checks only.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for study in audit_panel_embedding audit_panel_quotient audit_panel_partitions; do
  for f in "" "--published" "--full" "--full --published"; do
    python -B -m "experiments.structure.$study" "$ROOT" "$VAL" "$ADR" "$REFS" $f
  done
done
python -B paper/plot_panel_edits.py
python -B -m pytest -q -p no:cacheprovider tests/test_panel_{embedding,quotient,partitions}{,_tables}.py tests/test_panel_edits_plot.py
```

The first eight ranks are part of the 500. For a replay of existing results use the last flag pair alone. The SHA-256 digests cover the private full receipts.

```text
panel_embedding    d99906ed246086961574adaa165fb75ee7918aabc9e6f64542fc577ca198c27f
panel_quotient     4f823a35f9dddf7f4fc4a1f13f84e39fe52d0c0c4df309b83316c64a7a7f7aea
panel_partitions   a5a68978d49b128faf81f890159c7c0ac5e6757ac463f63cf62c4d26b1bd0b31
```
