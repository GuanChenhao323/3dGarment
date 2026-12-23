# S96. Splitting the decision introduces more false slack

[Protocol](role-tree.md) · [Design counts](../reports/role_tree.csv) · [Paired changes](../reports/role_tree_pairs.csv) · [Seam counts](../reports/role_tree_confusion.csv) · [Screens](../reports/role_tree_gate.csv)

A seam can have two plausible directions of gathering. Neither direction alone may outscore equality, although together they do. We tested whether pooling such evidence and fitting separate decisions for operation and donor would recover complete designs. Direct exactly reproduces the Adjacent reader of [S94](adjacent-roles-results.md) and [S95](supplied-roles-results.md). Tree first decides whether a seam requires slack, then fits the kind among training seams with slack and the donor among seams of that kind. Every approach uses the same training median per directed operation and address.

## First generated layouts

All 500 development images are included. Each cell gives design counts with every type correct, then every direction, then every numerical request within the 3 mm test. Each success needs a consistent anonymous cyclic correspondence. The last column supplies the true boundary and uses strict edge identities. It is a privileged diagnostic.

| Decision | First Flat | First Star | Supplied layout |
|---|---:|---:|---:|
| Direct | 148 / 136 / 75 | 147 / 135 / 71 | 305 / 281 / 135 |
| Pooled scores | 146 / 134 / 74 | 146 / 134 / 70 | 305 / 280 / 132 |
| Refit type | 146 / 134 / 74 | 145 / 133 / 70 | 303 / 279 / 132 |
| Tree | 146 / 132 / 74 | 145 / 130 / 70 | 303 / 271 / 132 |
| Three types at root | 148 / 134 / 75 | 147 / 132 / 71 | 305 / 274 / 136 |
| Tree without image residual | 109 / 97 / 70 | 109 / 96 / 67 | 228 / 198 / 122 |
| Tree with displaced residual | 106 / 100 / 69 | 105 / 98 / 66 | 227 / 201 / 122 |

Tree repaired one set of types and lost three on Flat. It gained one directed set and lost five, a change of −0.80 percentage points with a descriptive 95% group bootstrap interval of −1.62 to −0.19. Neither generator gained a numerical match in aggregate. Tree and Refit type assigned identical types on every seam. Fitting the donor separately cost two net direction matches on Flat, three on Star and eight with partners supplied. We do not advance Tree to a coordinate experiment.

## What changed on unfamiliar graphs?

With the 42 intended layouts supplied, Tree reduced the number of ease seams called gathers from 59 to 54 of 122. At the same time it marked 84 of 1,554 equal seams as requiring slack, up from 61. Complete type matches fell from eight designs to seven. A three-way root made 53 ease-to-gather errors and 58 false slack calls but also classified fewer true gathers correctly, 414 versus 422. It recovered all types on seven designs. Neither partial improvement justifies changing the predictor. The [overlap audit](reader-overlap-results.md) asks whether the same designs keep failing.

The source labels follow the [harvesting convention](../sewable/harvest/hooks.py). Some nonunit ruffle ratios below 1.10 become ease bounds. The [sensitivity analysis](ease-semantics-results.md) distinguishes that convention from a directly specified ratio. These tests establish agreement with the recorded operations only.

## Reproduction

Use the [S95 setup](supplied-roles-results.md#reproduction). Omit `--published` for new predictions and run grading with `--first` followed by grading without flags. For a replay use

```bash
"${cpu[@]}" "$s/predict_role_tree.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_role_tree.py" "$ft" "$star" "$paired" "$refs" --published
```
