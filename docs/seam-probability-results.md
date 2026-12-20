# Choosing the graph and choosing the instructions

On 500 development images the original Joint proposal with the training vote recovered **100 complete ordered programs**. Scoring four proposals by the probability of meeting the seam tolerance gave 102. A local vote on the original proposal gave 107. With both changes we obtained 109 in a secondary comparison. No method recovered every operation type on a single new multigraph. These are discrete program checks before drawing or simulation. The candidate count of 2,000 comes from four proposals for each development image. The reserved E1 test uses different images and remains unscored here.

## Changing a feasible ranking

[Protocol](seam-probability.md) · [Counts](../reports/mass_counts.csv) · [Paired differences](../reports/mass_pairs.csv) · [Decision](../reports/mass_gate.csv)

An image predicts cut lengths less precisely than the 3 mm sewing tolerance. We integrated over uncertainty in those lengths. A join gains score when the image increases the probability of landing in its allowed receiver interval relative to a training prior. The sum can distinguish two partner assignments even when both cover the same edges. We estimated errors by leaving one observation out of the length readout, with the original feature model and normalization fixed. This does not measure errors on a separately trained feature model. All 16 pilot selections agreed at 32 and 64 quadrature nodes. The largest absolute change in total cost was 0.04634.

Each selector received the same four plans per image. For grading, all used the original winning procedure code at each selected address. An equal-length **selector** therefore still emits the same procedure types as other selectors on the same plan. All orders include flip. Full recovery requires the type, donor and independently checked numerical instruction at every join within one ordered correspondence.

| Selection | Graph | Order | Type | Donor | Full | Graph / 111 unseen | Graph / 42 new |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Joint | 316 | 301 | 166 | 158 | 100 | 37 | 6 |
| Saturating point cost | 316 | 301 | 167 | 160 | 103 | 37 | 6 |
| Measured labels | 320 | 305 | 169 | 161 | 102 | 38 | 5 |
| Equal selector | 320 | 306 | 169 | 161 | 102 | 38 | 5 |
| Shift image | 311 | 296 | 165 | 157 | 100 | 36 | 7 |
| Prior spread at both means | 317 | 304 | 168 | 160 | 100 | 38 | 6 |
| Procedure probability | 322 | 306 | 170 | 162 | 102 | 39 | 6 |
| Any of four per metric, with references | 375 | 350 | 183 | 174 | 106 | 54 | 14 |

Of 26 procedure switches, nine corrected a graph and three broke one. The paired difference against Joint was +1.2 percentage points (95% image interval −0.2 to +2.6). Against the shifted image it was +2.2 (+0.4 to +4.0), but against equality it was +0.4 (−0.8 to +1.6). The procedure and equal selectors passed exactly the same set of full programs. The original point cost passed one more. With these votes held fixed, perfect selection can add at most four more complete programs to Procedure. The drawing criterion failed.

## Where the vote loses types

[Diagnostic](seam-menu-audit.md) · [Minimum errors](../reports/menu_counts.csv) · [Witness confusions](../reports/menu_errors.csv)

We replayed 301,662 training joins and all four proposals per design. The first key specifies the two named positions, flip and panel edge counts. The next omits counts. A third uses the occupancy strings rooted at the proposed edges. We excluded symmetric ties at that level as in training. For each design we minimized the number of type changes over proposals, order-preserving component maps and one-to-one component assignments. Each seam contributes once. The zero-change vote cases agreed with independent grading. Columns below count designs where a reference-assisted choice can recover every type, with the denominator including proposals that fail structurally.

| Designs | Any ordered plan | Winning vote | Any type at first applicable key | Any type across eligible keys |
|---|---:|---:|---:|---:|
| 500 | 350 | 183 | 343 | 348 |
| 111 unseen contours | 39 | 7 | 37 | 38 |
| 42 new multigraphs | 8 | 0 | 7 | 8 |

On the eight structurally reachable new graphs, the best vote correspondences still required **88** type changes. Of those, 33 gathers should have been ease, 29 gathers should have been plain, 15 plain should have been gathers, ten plain should have been ease and one ease should have been a gather. In these deterministic minimum-error witnesses 82 correct types existed at the first key. Six required broader keys. Other equally good correspondences can distribute errors differently. The support test permits independent type choices and ignores the donor and numerical amount. It gives no inference-time access to the correct choice. The other 34 designs had no ordered candidate.

## Predicting alternatives without references

[Protocol](address-neighborhood.md) · [Counts](../reports/contextvote_counts.csv) · [Paired comparisons](../reports/contextvote_pairs.csv) · [Decision](../reports/contextvote_gate.csv)

We kept each selected graph fixed. For a join we used the 25 nearest training occurrences of its lookup key. Similarity used overlap of the complete sets of generated addresses, frozen image features, or their sum. We split votes across cutoff ties. Every directed class retained its original class-conditional training amount. This changes the selected class and can therefore change the emitted amount. We sealed predictions before using references.

| Vote on Joint | All types | All donors | Full / 500 | Full / 111 | All types / 42 | Full on procedure selection / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 166 | 158 | 100 | 2 | 0 | 102 |
| Generated addresses | 164 | 157 | 107 | 3 | 0 | 109 |
| Image | 168 | 158 | 107 | 2 | 0 | 109 |
| Combined | 169 | 159 | 107 | 2 | 0 | 109 |
| Combined with shifted image | 166 | 160 | 104 | 2 | 0 | 106 |

Combined gained seven complete programs and lost none against the original vote (+1.4 points, 95% image interval +0.4 to +2.6, 325 contour groups +0.39 to +2.75). It gained and lost one each against address overlap, and two each against image only. All seven net gains were on familiar contours. All-type recovery on unseen contours fell from six to three. Only four new graphs had the required order under each of the two fixed selections. Neither the combined cue nor its new-graph generalization passed the screen. These repeated development comparisons condition on a single fit. They do not establish a benefit in garment fidelity or assembly. We retain the existing planner.

The next structural question is whether the missing ordered structures can be produced by recombining local options from the four image proposals. The [dictionary study](ordered-dictionary-results.md) shows that the full training vocabulary admits all 42 target orders with reference assistance. The proposals actually generated here cover eight. A bound using just the generated local options would distinguish a loss during global assembly from a failure to propose the needed options.

## Replay

Use the private paths and single-thread environment from [the length study](length-before-links-results.md). The earlier predictions, votes and scores are prerequisites. Use the same Python environment on the research host. No dataset files, instance outputs or checkpoints belong in Git.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/fit_seam_spread.py "${d[@]}" "$paired" "$star"
twice scripts/rank_seam_probability.py "$star"
twice scripts/grade_seam_probability.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_seam_menus.py "$star" "$paired" "$refs" "$fit"
"${cpu[@]}" scripts/predict_address_neighbors.py "${d[@]}" "$paired" "$star"
twice scripts/grade_address_neighbors.py "$star" "$paired" "$refs"
```

The menu audit and neighbor prediction run a 16-design pilot internally before all 500. Add `--published` to each grader and the menu audit separately to check all private records and public aggregates. Run the three test files `test_seam_probability.py`, `test_seam_menu.py` and `test_address_neighbors.py` under pytest.
