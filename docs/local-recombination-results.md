# The second local choice changes the opportunity for new graphs

[Protocol](local-recombination.md) · [Local choices](../scripts/local_choices.py) · [Feasibility solver](../scripts/anonymous_cover.py) · [Replay and checks](../scripts/measure_recombination.py)

All nine models in the [repeat experiment](typed-repeat-results.md) scored the same panel masks and groups of links between panel slots. At each slot and pair of slots, we stored all final choices and marked the top one and two alternatives under each model's own structural logits before solving. These ranks include absence. We replayed the selected action sequences, objectives and instructions on all 500 images before using references. This diagnostic focuses on the 42 development designs whose panel multigraphs are absent from training.

## Opportunity with reference access

| Allowed choices | Both counts | Degree multiset | Panel graph | Signed contour |
|---|---:|---:|---:|---:|
| Pick one of nine whole proposals |14|–|11|5|
| Recombine emitted local choices |16|11|11|6|
| Add each model's top one |16|11|11|6|
| Add each model's top two |35|24|23|13|
| All training options |42|42|42|40|

[Whole proposals](../reports/repeated_coverage.csv) · [Recombination](../reports/local_recombination.csv). Each cell is the number of images for which a plan can meet that requirement. A different witness is allowed for each image and metric. All menu tests returned either a witness or infeasibility. A reference-informed solver picked the plans. These counts are upper bounds for structural selection with these exact menus. They do not evaluate the quality of coordinates, instructions or assembly.

On the 28 images with no original proposal getting both totals right, the top-two menu admits both totals on 21, the correct degree multiset on 12, the graph on 11 and the signed contour on six. Recombining only the emitted local choices admits both totals on two of 28 and the correct graph on zero. Of the 12 graph opportunities added by the second choices, 11 were therefore inaccessible even at the count level in the original nine whole plans.

## Why the test allows a different panel assignment

A binary variable selects one option for each panel or pair of panels. At every edge the panel mask must agree with the number of selected links that use it. The original action limit, exclusivity and minimum stitch count remain in force.

For graph feasibility a reference panel can occupy any slot with its degree. Each target panel is assigned once and each present slot receives one panel. Each nonempty group of target stitches is routed between its assigned slots with the original multiplicity. A loop must stay on one slot. Routing variables sum to the chosen panel assignments at both ends and to the selected group of links. Hence every target link group is accounted for, and no additional link group can be introduced.

For signed contours a panel state also chooses a cyclic shift and the exact mask after that shift. The selected links must join the shifted indices with the requested sewing flip. Endpoint order in serialization is immaterial. A direct match under the original names is used as a shortcut only when it supplies a full witness. Otherwise names are free to change. All positive witnesses pass an independent parser and graph comparison. The tests compare the solver to exhaustive enumeration on small menus with repeated links, a loop, an isolated panel, a change of names, a rotation and an incorrect flip.

## Next decision

The second-choice menu meets the predeclared development threshold. First isolate which additional decisions are needed. A direct test of the image-only selection rule must run blind on all 500, including rejections. The full vocabulary can represent all target graphs within this study. Its panel names and link vocabulary still limit coverage outside this dataset.

## Replay

Use the shell environment and twice function from [the original study](typed-links-results.md#replay) after the [repeats](typed-repeat-results.md). On fresh output directories run the three stages below. For sealed results run the two published checks directly.

```bash
twice scripts/repeated_coverage.py "$star"
twice scripts/local_choices.py "${d[@]}" "$star"
twice scripts/measure_recombination.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/repeated_coverage.py "$star" --published
nice -n19 "$py" -B scripts/measure_recombination.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B -m pytest -q -p no:cacheprovider tests/test_repeated_coverage.py tests/test_anonymous_cover.py
```
