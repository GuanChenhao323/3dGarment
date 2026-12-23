# S95. Reading the intended edges reveals a type error on 34 of 42 unfamiliar designs

[Protocol](supplied-roles.md) · [Design counts](../reports/supplied_roles.csv) · [Seam confusion](../reports/supplied_roles_confusion.csv) · [Paired changes](../reports/supplied_roles_pairs.csv)

This diagnostic supplies the true panel slots, edge counts, seam partners, positions and flips to the frozen [S94 readers](adjacent-roles-results.md). The predictor discards coordinates and curve classes and receives no target commands. The assignment of the correct partner to every edge is privileged information. The results below assess command inference with that help. They cannot replace the generation comparison.

## Complete designs

For each design, every reference edge must carry the correct operation. Direction requires the correct donor as well. Numerical success adds the S85 receiver check with a 3 mm tolerance. All 500 development designs stay in the denominator. The last three columns show the 42 whose anonymous connection graph was absent from training.

| Reader | All types | All directions | All values | Types / 42 | Directions / 42 | Values / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 294 | 271 | 130 | 5 | 5 | 1 |
| Address | 298 | 272 | 133 | 5 | 4 | 1 |
| Size | 301 | 279 | 136 | 6 | 5 | 2 |
| Adjacent | 305 | 281 | 135 | 8 | 6 | 2 |
| Structure | 228 | 205 | 124 | 10 | 6 | 2 |
| Shift | 224 | 201 | 123 | 9 | 4 | 1 |

Adjacent gained 22 and lost 11 type-complete designs against Original. The change was 2.20 percentage points, with a descriptive 95% interval of 0.00 to 4.46 from resampling 325 groups. Against Size it gained five and lost one, a net 0.80 points with interval 0.00 to 1.86. This passes the supplied-input type screen. Size retained one more numerical success overall. Allowing a consistent anonymous renaming and rotation changed Adjacent's numerical count from 135 to 137 and left its type and direction counts unchanged. The analogous counts for the 111 unfamiliar boundaries were 34, 32 and 12 with either assignment.

On the 42 unfamiliar designs, Adjacent gained five and lost two sets of types against Original. Structure and Shift both surpassed it on type counts in this small subset. These data do not establish an image advantage on unfamiliar graphs. Relative to [S93](full-readout-results.md), a supplied layout can contain panel states unavailable to the generator. The full-vocabulary ceiling in S93 therefore does not bound a reader given the intended layout.

## Which operations need better evidence?

![True and predicted types on unfamiliar graphs](../paper/supplied_roles.svg)

All 14,266 reference seams had a known address and their true type had occurred at that address in training. Among the 42 unfamiliar designs, two succeeded numerically, 34 first failed on type, two on direction and four on value. Errors in later stages can coexist with a type failure.

For Adjacent, 59 of 122 ease seams became gathers. Of the 23 designs with ease, 17 had at least one missed ease. Correct gather types were much more frequent at 422 of 518, yet only 103 gathers passed the numerical check. Eighteen of 40 designs with gathers had at least one gather misclassified. The number of designs with a missed type overlaps across types. The seams within a design are dependent.

The first priority is to separate ease from gather while tracking false conversions of equal seams into either class. In a fixed-layout test, factor the type decision into whether slack is needed and which operation creates it. Compare a direct five-role reader with and without that factorization using the same data and preserving median values. Keep a matched generated-layout comparison. The supplied-layout gains did not transfer to the first S94 predictions. Any subsequent role improvement still needs an independent test of the gather values before drawing.

## Reproduction

Use [S94](adjacent-roles-results.md#reproduction). For new records, omit `--published` from prediction, then run grading with `--first` and again with no flag. Replay and draw the figure using

```bash
"${cpu[@]}" "$s/predict_supplied_roles.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_supplied_roles.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" -m experiments.structure.plot_supplied_roles
```
