# Predicting operations before choosing sewing edges

Holding the image-generated sewing graph fixed, changing the way the model predicts operations raised complete directed graphs from 196 to 213 of 500. When the model also predicted the graph, choosing contact counts first recovered two directed graphs on the 42 unfamiliar examples. Committing to the most likely complete bundle in one step did worse overall. None of these scores tests the numerical amounts, their edge positions or their execution.

## S47. Is the target vocabulary missing?

A positive pair is a pair of panel slots with at least one stitch. A bundle records the multiset of seam operations between them. If several stitches connect two panels, changing their order leaves the bundle unchanged. Directed bundles distinguish which panel supplies the excess fabric on each ease or gather. On self joins the two sides have the same panel name. We defer the choice of edge until binding.

We indexed the 10,000 training programs and asked which local target decisions occurred in that index. The [support protocol](incident-support.md) treats two occurrences in different designs separately. “Covered” requires training examples for every target unit, potentially different examples for different units. Exact prediction also requires no extra unit. Queries for this diagnostic use target names. The 42 multigraphs are novel up to panel renaming, within the same procedural source.

| Target unit | Occurrences on 42 | Missing occurrences | Designs covered | Every unit seen at least five times |
|---|---:|---:|---:|---:|
| Entire roster of panels | 42 | 12 | 30 | 16 |
| Individual panel | 828 | 0 | 42 | 42 |
| All the neighbors of one panel with stitch counts | 828 | 4 | 41 | 35 |
| All the neighbors with directed bundles | 828 | 21 | 32 | 18 |
| Single positive pair with directed bundle | 1,403 | 0 | 42 | 41 |

The corresponding single-pair vocabulary covered all 8,359 positive occurrences across the 500 targets. Coverage of positive pairs does not check whether a model can select absent contacts or combine the decisions in a consistent order. The whole-panel directed representation lost ten of the 42 designs. This triggered a test at the pair level.

On the 42, the original Coupled prediction first differed at panel count on 17, at names on three, at contact presence on 14, at multiplicity on three and at type on five. This hierarchy uses a fixed naming convention. The name-independent [S46 relaxation](panel-source-choice-results.md) reproduced 118 possible complete incident assignments on 500, four on 111 unfamiliar contours and zero on the 42.

[Coverage, rarity and hits](../reports/incident_support.csv) · [First disagreement](../reports/incident_first.csv)

## S48. What does the image tell us about the operations?

The [prediction protocol](typed-pair-decoding.md) treats the absence of a join as an option only when both panels are present. Training gives 202 possible slot pairs. Every class of a pair represents a multiset including the empty option where observed. Regress its indicator on the S27 image kernel with a free intercept and a .05 ridge penalty. A linear map from training indicators to scores means that summing class scores over bundles of the same size exactly recovers the separate regression for that count. We checked both the algebra on synthetic data and the resulting S27 Local decisions on every image.

**Count** selects the size with the greatest summed score and then the best bundle of that size. **Joint** selects the single highest scoring bundle, which can change both multiplicity and connectivity. **Mode** and **Shift** use Count's multiplicities and select roles by training frequency or the next image's scores. **Fixed** retains the original Coupled panel slots and multiplicities and applies the same image readout to the roles alone. All arms use a single blind prediction.

For grading, a bijection must map all predicted panels to all reference panels, including those without stitches. On each pair it must preserve the number of stitches. The next column also requires the operation multiset. The directed column also requires each inter-panel donor to map to the correct side. The implementation represents the two orientations as arcs with opposing donor labels. The evaluator allows relabeling without making independent decisions about a panel at different stitches.

| Method | Count graph / 500 | All types / 500 | Directed / 500 | Directed / 111 | Directed / 42 |
|---|---:|---:|---:|---:|---:|
| Coupled | 321 | 211 | 196 | 8 | 0 |
| Fixed | 321 | 230 | 213 | 13 | 0 |
| Mode | 325 | 142 | 131 | 5 | 1 |
| Shift | 325 | 121 | 110 | 2 | 0 |
| Count | 325 | 232 | 216 | 15 | 2 |
| Joint | 316 | 229 | 212 | 15 | 2 |

**The joint decoding hypothesis failed.** Joint gained one directed graph and lost five against Count, a change of −0.80 percentage points (95% paired interval −1.85 to 0). The graph count fell by nine. The two directed successes on the unfamiliar multigraphs were exactly the same predictions in both arms. Mode also recovered one such graph.

**The role readout passed the discrete criterion.** Fixed gained 31 and lost 14 against Coupled, +3.40 points (95% interval +0.75 to +6.32). It gained five and lost none on the 111 unfamiliar contours. Even after removing the most favorable contour group, the net gain across 500 would be 15. Intervals use 10,000 paired resamples of 325 contour groups. Count gained 91 and lost six against Mode and gained 116 and lost ten against Shift. This is evidence that the image contributes to selecting discrete operations. The [binding protocol](bind-contact-roles.md) tests the harder question of what survives when predicting the actual edge assignments and amounts.

[All scores](../reports/contact_role_counts.csv) · [Paired changes](../reports/contact_role_pairs.csv) · [Decision](../reports/contact_role_gate.csv)

## Reproduction

Use the private server setup and prior archives in [S42](visual-seam-vote-results.md#reproduction). S47 uses S42 assignments and S48 reuses the blind S27 rosters and image features. For fresh S47 or S48 scoring run each command with `--first` and then without flags. The prediction command runs both pilot and full cases with one fitted model. On a new prediction run use seed 48 and omit `--published`.

```bash
s=experiments/structure
"${cpu[@]}" "$s/incident_support.py" "${args[0]}" "$star" "$paired" "$refs" --published
PYTHONHASHSEED=91 "${cpu[@]}" "$s/predict_contact_roles.py" "${args[0]}" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_contact_roles.py" "${args[0]}" "$star" "$paired" "$refs" --published
```

S47 revision 4a705582 produced pilot 0d9c7789 and full receipt af1b58c9. S48 prediction 0fafe292 produced aacc10ee and cfb9f7f5. Grading 97526846 produced b37d4484 and 05f31aea. Only aggregates are published.
