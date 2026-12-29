# S254. Composing image regions and sewing plans

[Training](../experiments/structure/train_composition.py) · [Inputs](height-composition.md) · [Primary scores](../reports/composition_scores.csv) · [Paired differences](../reports/composition_pairs.csv) · [Exposure](../reports/composition_exposure.csv) · [Gate](../reports/composition_gate.csv)

We assigned each panel mask and each collection of links between two panels to one half of a garment using its typical training height. Two layouts can exchange their lower halves when the upper decisions require the same lower edge addresses and vice versa. The resulting two action streams must compile. Each local decision appears once across both outputs, including its direction and operation class. The construction gives no guarantee that a matching set of dimensions exists.

We found 198 distinct cross-boundary signatures. Among 10,000 training images we could swap 821 pairs using the fixed matching schedule. The 1,642 products covered 861 named panel graphs. Of these graphs, 492 were absent from the original named collection and accounted for 562 products. The remaining products still differed from their parents. A named graph records which panels are present and how many stitches connect each pair. It ignores the details of the curves.

Aligned exchanged the lower visual features and lower decisions together. Static used the identical new targets with the original images. Marginal used the same composite features as Aligned but learned structural decisions and used training frequencies for instructions. The vision descriptors may carry information across the split, so the composites approximate the appearance of the new layouts. All three fits shared the original Height model's parameter count, starting weights, training order and 18 epochs. Six epochs used the products in place of the two originals. All development images were unaltered.

## Autonomous generation

All arms returned a layout on all 500 development images. Counts requires both the right number of panels and the right number of stitches. Graph retains parallel joins and self joins, allowing panel renaming. Signed also retains cyclic order and flips. Exact further records the locations and counts of free boundary edges. The final two columns are a separate test using the original panel names and edge indices. An exact structural match need not have the original names.

| Group | Fit | Counts | Graph | Signed | Exact | All addresses | Named program |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Height | 340 | 331 | 323 | 195 | 155 | 77 |
| | Aligned | 339 | 331 | 317 | 196 | 156 | 77 |
| | Static | 335 | 327 | 319 | 194 | 160 | 76 |
| | Marginal | 348 | 339 | 328 | 209 | 159 | 74 |
| Unfamiliar 111 | Height | 41 | 38 | 32 | 9 | 8 | 4 |
| | Aligned | 37 | 34 | 27 | 6 | 8 | 4 |
| | Static | 33 | 31 | 27 | 4 | 7 | 3 |
| | Marginal | 44 | 40 | 35 | 12 | 10 | 4 |
| New graphs 42 | Height | 8 | 8 | 6 | 4 | 1 | 0 |
| | Aligned | 6 | 6 | 4 | 2 | 1 | 0 |
| | Static | 3 | 3 | 3 | 1 | 1 | 0 |
| | Marginal | 10 | 9 | 8 | 5 | 2 | 0 |

On new graphs Aligned gained no signed orders over Height and lost two. Across 500 designs it gained six and lost twelve (−1.20 percentage points, 95% contour-group interval −2.90 to +0.41). Graph recovery tied at 331 while the number with the correct graph but a different signed order grew from eight to fourteen. In the novel subset Aligned missed 36 stitch counts. Of the six correct totals all six had the correct graph, and two lost cyclic order or flips. Against Static on 42, Aligned gained two signed orders and lost one. The original decision required at least nine successes on these designs and at least 318 overall. **Do not advance Aligned to coordinate generation.**

Five novel targets had their named graphs in the synthetic rows. One additional graph appeared after allowing panel renaming. Of these six, Aligned recovered one signed order and Height recovered three. On the 36 still absent both recovered three. These are small observational groups. A match of the graph does not imply that its signed order was in the synthetic schedule.

## Do commands survive a change of panel names?

In a [secondary test](../reports/composition_order.csv) we required a single correspondence that preserves sewn order and flips, then operation types, donor sides and the 3 mm receiver criterion. This can accommodate a rotated start vertex or renamed panel. The named test does not require the flip bit. Neither endpoint implies the other. For instance 74 of the 77 Aligned named hits also passed under signed order.

| All 500 | Signed | All types | All directions | Full | Lookup on same plan |
|---|---:|---:|---:|---:|---:|
| Height | 323 | 211 | 201 | 119 | 110 |
| Aligned | 317 | 211 | 199 | 115 | 108 |
| Static | 319 | 222 | 206 | 117 | 108 |
| Marginal | 328 | 173 | 162 | 108 | 108 |

On the same Aligned plans, predicted commands gained eight full programs over lookup and lost one (+1.40 points, [paired interval](../reports/composition_order_pairs.csv) +0.21 to +2.68). Against Height, Aligned gained none and lost four. On new graphs, even the reference-assisted union of the four proposals by endpoint recovered only 13 correct counts, 12 graphs, ten signed orders, two sets of correct directions and zero complete programs. The union uses the reference for selection. No individual method achieved all these counts. On the four correctly ordered Aligned proposals, none recovered all operation types. Numerical calibration alone cannot rescue those four outputs with their existing roles.

## What an exhaustive choice of training parents could supply

The [supplementary search](../experiments/structure/composition_bound.py) uses reference answers. It considers only the 42 new panel graphs. It measures support for training augmentation and cannot measure autonomous generation. For each split of the four training windows, take an upper plan from one training garment and a lower plan from a second. Require the same crossing signature, both named halves to change and both products to compile under the original action and live-pointer limits. The two additional cuts are diagnostics. Neither was used in training.

For a fixed interface, a panel's number of sewn edges is determined entirely by the panel mask from its own half. Thus the multiset of degrees on the target must equal the union of the two half multisets, with multiplicities. Index candidate lower halves by their interface and degree multiset. For every upper half subtract its degrees from the target and retrieve all complementary lowers. This prefilter cannot reject a graph match, including cases with isolated panels and self joins. Skip a duplicate product only after finding a valid complementary plan. Check graph isomorphism, the original named panel counts and pair multiplicities, cyclic order with flips, and exact placement of free edges. The search stops early only if every endpoint has a witness. Different columns may have different witnesses. The union across cuts also permits a different cut for each endpoint.

[Support by cut and exposure](../reports/composition_bound.csv). The first, middle and last cuts follow one, two and three upper windows, respectively. Placement thresholds from top to bottom are 1,250, 900 and 550 mm. A witness does not check commands, numerical recovery, contour coordinates or physical feasibility.

| Training split | Graph | Named graph | Signed | Exact |
|---|---:|---:|---:|---:|
| After first window | 6 | 6 | 6 | 5 |
| After second window, as trained | 12 | 10 | 11 | 9 |
| After third window | 6 | 5 | 6 | 4 |
| Any single split | 17 | 15 | 16 | 13 |

The actual schedule exposed six graphs. Exhausting the middle split could supply at most six more. Even choosing the best of three cuts per target leaves **25 of 42 graphs** outside the two-parent exchange. This limits direct synthetic coverage, not neural generalization. In contrast, the [full local dictionary search](ordered-dictionary-results.md) had structural witnesses for all 42. Keep the original Height fit. Future compositional work should identify smaller sets of connected decisions whose interfaces remain valid beyond a single horizontal division, and measure role and numerical support before training.

## Reproduction

Use the environment from [S245](height-study-replay.md) and keep the original Height training, inference and reference archives. Run the following commands in order on the research server with a fresh study directory. Add `--published` to the full generation and diagnostic commands and to the primary grading command to verify existing outcomes after the tables have been committed.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_spatial_composition.py tests/test_grade_composition.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_composition "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_composition "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_composition "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/composition_fit/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_composition "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/composition_fit/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_composition "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/composition_fit/all/done.json"|cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_composition "$star" "$paired" "$refs" "$(sha256sum "$star/composition_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_composition_order "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_composition_order "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_composition_order "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_composition_bound.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.composition_bound "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.composition_bound "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.composition_bound "$star" "$paired" "$refs" "$(sha256sum "$star/composition_grade/all/done.json"|cut -d' ' -f1)" --full
```

The [training protocol](height-composition.md) was committed at `d3f6b3c0`. Training code `3c6a55df`, layout selection and scoring `f3dbed5a`, supplementary checks `54c3428e`. The ceiling calculation was added at `89c65c03` before examining the development results. Commit `05ba061e` extracts incidence from annotated reference stitches and leaves the complete labels for instruction scoring. Full receipt prefixes are `66a8adeb24bbda69` for training, `2d75def1c57e3fae` for inference, `5ec46efbda7509af` for primary grading, `ca098288903a74c1` for ordered commands and `3789f388e14fe163` for exchange support.
