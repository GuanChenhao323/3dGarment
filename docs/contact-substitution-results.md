# How far can local changes to a sewing graph go?

The [S36 Star pool](contact-recombination-results.md) already contained all 15 graphs reachable by mixing the original count choices on the 42 unfamiliar designs. Opening local alternatives raised graph coverage to 16 and signed order coverage from ten to eleven. **Matching the original number of outputs on every image reduced those counts to 14 and nine.** The same single design had a complete program with exact cyclic positions throughout.

![Gains under a fixed cap and losses at matched output counts](../paper/contact_substitutions.svg)

## What changed

The [frozen S38 protocol](contact-substitutions.md) kept the 500 development images and learned count alternatives from 10,000 training patterns. For each original S27 proposal we tried changing one stitch count or two counts sharing a panel. The proposal could delete contacts or use positive counts observed for that panel pair during training. At least one count had to be unavailable from the original predictions for this image. Panel lists were unchanged. This restriction isolates what can be gained by expanding the contact vocabulary.

We kept all original predictions and the earliest S36 Star additions up to 32 slots. We then filled the remaining slots from the new alternatives and backfilled with Star if necessary. Pair ranked new alternatives by predicted agreement on panel presence and pair counts. Joint added agreement on the full set of neighbors at each panel. Shift used the next image's Joint scores to rank the same new alternatives. All three used the same candidate lists, image regression fit and per-image output counts. As a separate budget check defined before scoring, we truncated each final list to the number of outputs Star actually produced for that image.

## Which gains survive a matched comparison?

| Method | Outputs on 42 | Graphs on 500 | Graphs on 111 | Graphs on 42 | Signed order on 42 | Exact positions on 42 | All types on 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Star | 2,060 | 412 | 61 | 15 | 10 | 6 | 2 |
| Pair | 2,688 | 414 | 62 | 16 | 11 | 6 | 2 |
| Joint | 2,688 | 417 | 63 | 16 | 11 | 6 | 2 |
| Shift | 2,688 | 410 | 60 | 14 | 9 | 5 | 2 |
| Pair, matched | 2,060 | 410 | 60 | 14 | 9 | 5 | 2 |
| Joint, matched | 2,060 | 412 | 60 | 14 | 9 | 5 | 2 |
| Shift, matched | 2,060 | 410 | 60 | 14 | 9 | 5 | 2 |

On the 42 designs, each reader considered 175,137 distinct local changes summed over images. Each retained 1,588 and displaced 960 earlier proposals. Joint gained two graphs and lost one. Both gains reached signed order and one earlier signed order was lost. None changed full program recovery. The three matched variants each lost one graph and one signed order without a gain. Truncation keeps the original Star predictions unchanged on images where the earlier pool had at most 32 slots. It tests this particular allocation policy. It does not rule out other ways of spending the same number of slots.

All rows measure whether **at least one candidate** attained an endpoint. Evaluation used the reference to identify graph hits. We decoded all 19 such Joint candidates on the 42 with the frozen S27 decoder, including reuse of existing plans. None was rejected. Neither Pair nor Joint recovered a single graph on the 500 when restricted to its first *new substitution*. This diagnostic excludes unchanged parents. It is a different task from selecting among all the outputs.

## What would perfect ranking buy?

Of the 27 previously missing graphs, nine had no proposed list with the correct panel count. On another 14 the correct count was possible but no allowed change gave the desired graph. We checked every eligible changed graph for these failures, skipping only impossible panel counts, numbers of distinct connections and total multiplicities. Success allows renaming panels. Four designs admitted a correct change, of which Joint recovered two. Even retaining every earlier hit and choosing new alternatives with the reference would cover at most 19 of the 42 graphs. This bound applies to S36 plus the specified edits of original S27 parents.

Joint failed the required net gain of two unfamiliar graphs. It tied Pair on graphs and signed orders in that subset. Both gained one net order, so the separate stopping condition for no gain also did not fire. We retain the existing comparison method. These repeatedly inspected development cases come from the same procedural source. They cannot establish generalization beyond its component library.

[Graph comparison](../reports/substitute_graphs.csv) · [Search and displacement](../reports/substitute_search.csv) · [Order and instructions](../reports/substitute_order.csv) · [Reachability](../reports/substitute_ceiling.csv) · [Decision](../reports/substitute_gate.csv)

## What displaced the earlier success?

The following checks are post hoc. Among 202 named pairs joined in training, 110 were always connected whenever both panels occurred. This empirical regularity could fail on new designs. We used it to audit the model's choices. Joint omitted at least one such connection on 158 of 500 first substitutions and 24 of 42 in the unfamiliar subset. On that subset, 798 of its 1,588 retained new choices had an omission. Filtering the ranked new choices by this criterion still did not produce a correct first Joint substitution on the 42.

We next kept **all** Star proposals and used only empty slots for additions in their original rank order. This check requires no new plans. On the 42 the three readers still used 2,688 proposals apiece. Joint and Pair now each covered 17 graphs, 12 signed orders, seven exact contours and two complete sets of operation types. Shift retained the original 15 graphs and ten signed orders. The number of common programs stayed at one in every case. Protecting earlier successes improved graph coverage but did not extend recovery of the intended rules.

[All substitutions](../reports/substitute_audit_all.csv) · [Unfamiliar graphs](../reports/substitute_audit_novel.csv)

## S39. Can a different seam assignment restore the intended types?

We froze a [type inventory diagnostic](contact-inventory.md) on the original Star pool and the post hoc Joint allocation above. For every design with a correct signed order we minimized the number of type changes, independently for each condition. A design without a correct order cannot pass. Reassignment uses the reference and does not measure a deployable prediction. Donor direction, numerical error, free boundary positions and execution are outside this check.

- **Any seam** compares the totals of equality, ease and gathering across the whole garment. Half the sum of absolute count differences gives the minimum number of replacements.
- **Same panels** allows exchanges only among stitches on the same unordered panel pair. We enumerate rooted cyclic correspondences between compatible connected components, minimize the histogram deficit for each component pair, then solve a one-to-one assignment.
- **Fixed addresses** uses the [existing command distance](../experiments/structure/order_command_distance.py) to minimize wrong types while keeping each command on its own stitch.

| Pool | Signed orders out of 42 | Any seam | Same panels | Fixed addresses | Correct type sets under all three checks |
|---|---:|---:|---:|---:|---:|
| Star | 10 | 37 | 47 | 47 | 2 |
| Star plus Joint in unused slots | 12 | 45 | 57 | 57 | 2 |

The middle three columns count required replacements summed over designs with a correct order. Among the 12 designs, ten still need different type counts even with arbitrary reassignment. Across the 13 order-correct candidates all 368 panel-pair queries had training support for their predicted names and stitch count. Replacing the forecast by the most frequent type histogram for each such query raised the minimum error within panel pairs from 57 to 83. One additional design had a correct inventory and two lost it, leaving one correct case. We do not adopt this count baseline.

[Type errors](../reports/contact_inventory.csv) · [Coverage and decision](../reports/contact_inventory_gate.csv)

### Which types were confused?

For each design we considered all candidate and correspondence choices attaining its minimum type error at fixed addresses. For each directed confusion we minimized and maximized its count under that optimum. Concretely, the primary cost is the number of type errors multiplied by one plus the number of stitches. The secondary term adds or subtracts one for each error of interest. It cannot override a one-error improvement. The minima and maxima coincided for every cell.

| Predicted on the seam | Reference equality | Reference ease | Reference gathering |
|---|---:|---:|---:|
| Equality | — | 7 | 9 |
| Ease | 9 | — | 7 |
| Gathering | 15 | 10 | — |

Of 57 type errors, 41 involved gathering across nine designs. There were 25 extra gather predictions and 16 missed gathers. Diagonal entries are omitted. This [confusion analysis](../reports/contact_type_bounds.csv) concerns the best attainable assignment on the 12 order-correct designs. It does not estimate prevalence across all 500.

## S40. Which commands could the decoder actually choose?

We [recovered the operation sets](contact-type-support.md) available at the moment of prediction, before moving any free edges. We checked that every emitted instruction was present. The Exact menu fixes both predicted panel names, both edge indices, endpoint order and the sewing flag. Flag drops edge indices while preserving the ordered names and flag. Pair drops the flag as well. Each alternative retains the original amount associated with that training address and role.

The reference is allowed to choose one operation per stitch and one consistent signed cyclic correspondence per candidate. We minimize the number of errors separately for each endpoint. This is a best-case diagnostic on the same 12 order-correct designs from the 42.

| Menu | All types | All types and donors | All instructions within 3 mm | Minimum type errors | Minimum complete instruction errors |
|---|---:|---:|---:|---:|---:|
| Emitted | 2 | 2 | 1 | 57 | 144 |
| Exact | 9 | 9 | 1 | 6 | 112 |
| Flag | 12 | 12 | 3 | 0 | 60 |
| Pair | 12 | 12 | 3 | 0 | 60 |

The original vocabulary permits correct type and direction choices on nine designs. Choosing the best available option reduces type errors by 51, but still leaves 112 commands wrong under the full check. Pooling across edge indices covers all 12 type sets. The same distinction is present in the [original ten Star cases](../reports/contact_type_support.csv). Better type selection alone cannot close the numerical gap.

## S41. What does using one scalar per role discard?

We [reconstructed the value distributions](contact-value-support.md) of all 301,662 training stitches. Every role count and median matched the frozen decoder. For each address and split role we formed nested sets of equally spaced interior quantiles in log space. The sets have at most 1, 3, 7 or 15 values each. We also examined the training observations plus the median. This last set need not include interpolated quantiles. All values use the decoder's original conversion and clipping. Flag pools the sets for an ordered panel pair and flag **after** calculating them per address. It can therefore expose more than 15 values to one stitch.

| Values per address and role | Exact complete | Exact errors | Flag complete | Flag errors |
|---|---:|---:|---:|---:|
| Median | 1 | 112 | 3 | 60 |
| 3 quantiles | 1 | 96 | 3 | 49 |
| 7 quantiles | 1 | 81 | 4 | 36 |
| 15 quantiles | 1 | 43 | 7 | 13 |
| Observed plus median | 4 | 20 | 12 | 0 |

With pooled training values, all 12 signed orders admit commands that meet the 3 mm criterion. They amount to 12 of 42 designs under two layers of reference selection, first among graph proposals and then among allowed commands. These checks omit free positions and geometry. None of these oracle counts measures blind recovery. The same change covers the ten original order-correct Star designs, so the result also holds without the two new graphs.

Seven quantiles added zero complete designs at Exact and one at Flag. Neither met the minimum gain of two or half the available improvement. We rule out this compact selector under the registered test. A new reader should test whether it can use the larger pool **without a reference**. It should compare the same generated orders with the original lookup and a control using the wrong image, while keeping all failures and the same geometric solver. The [earlier amount study](amount-selection-results.md) found that improving individual commands could still cost complete programs. We therefore keep whole designs as the unit of success.

[Value coverage and errors](../reports/contact_value_support.csv)

## Reproduction

Use the [private server environment](heldout-choice-replay.md#commands-on-the-research-server) with the six-element `args` array ending in `$paired`, [S27 features and fitted models](contact-image-results.md#reproduction), and [the sealed S35–37 inputs](contact-recombination-results.md#reproduction). The following checks replay each stage, including the labels on the server. The chart uses only the published tables.

```bash
s=experiments/structure
PYTHONHASHSEED=93 "${cpu[@]}" "$s/substitute_contacts.py" "${args[0]}" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_substitutions.py" "${args[@]}" "$refs" --published
"${cpu[@]}" "$s/audit_substitutions.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/contact_inventory.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/type_confusion_bounds.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/contact_type_support.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/contact_value_support.py" "${args[0]}" "${args[1]}" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_substitutions
```

For a fresh private run with the archived inputs, use seed 38 and omit `--published` on the generator. For grading and inventory, run with `--first` in place of `--published`, then omit both flags. The audit only reads the two S38 stages. The 16 pilot records must reproduce in the 500. S40 and S41 read the S39 records and check the reproduced aggregates. The reference, per-design outputs and training files stay on the server.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Generate | cf1bb087 | 47d5d4c0 | cd4b1be4 |
| Grade | e51c9327 | 0e98923f | cc30bc62 |
| Allocation audit | 93520172 | Reads existing cases | cc30bc62 |
| Inventory | 9eaed6f7 | 4caf27d4 | f98f169b |
| Confusion bounds | 6c0f6482 | Reads inventory | f98f169b |
| Operation menus | 14fbc985 | Reads inventory | f98f169b |
| Numerical menus | 53a9c618 | Reads inventory | f98f169b |
