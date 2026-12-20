# Four proposals leave most new sewing orders outside the available choices

[Registered question](option-distance.md) · [Distance distribution](../reports/optdist_counts.csv) · [Necessary families](../reports/optdist_cause.csv) · [Optimization](../scripts/option_distance.py) · [Replay](../scripts/audit_option_distance.py)

The same image model made four structural proposals per design. If their local choices contain the right parts but the wrong combinations, a different assembly policy could still recover the intended sewing order. On the 42 new panel graphs this occurred twice. In contrast, 25 designs required **at least six** local decisions outside the proposed sets.

![Signed order and command ceilings across four image proposals](../paper/option_distance.svg)

## Measuring missing choices

A panel slot selects a mask of sewn edges, or absence. A pair of slots selects a complete group of joins between them, or absence. For each group g, collect the options M(g) used in any of the four proposals. Charge one for selecting an option outside M(g). This includes omitting a group if all four plans kept it. The cost measures missing decisions relative to the union of local options. It does not count the edits needed to transform any individual proposal.

The integer program maps each reference panel to one slot, mask and cyclic origin. Each reference connection selects a compatible set of indexed joins. Flow equalities at both ends couple these choices to the same panel assignment. Each output group can occur at most once. Loops impose both constraints on the same panel, and parallel links must come from the same bundle. We allow both serialization directions if present in training, without changing the sewing flip. Every solution respects the action budget. Total reference stitches bound the live stack on this cohort. Comparison preserves the cyclic order of the sewn edges and ignores free subdivisions.

For each group start with the cost of absence. Charge the difference between selecting a nonempty option and leaving that group absent. We checked both the integer optimum and its dual bound, recomputed the outside choices on the completed assignment, compiled every positive witness and verified it independently. A tiny exhaustive search covered different serializations, self joins, repeated connections, isolated panels and missing absences. On every design the highest reachable program stage agreed with the previous [full dictionary search](ordered-dictionary-results.md).

## Missing structural decisions

| Designs | Ordered in one plan | Additional by recombination | 1–2 outside | 3–5 outside | 6+ outside | Outside dictionary |
|---|---:|---:|---:|---:|---:|---:|
| All 500 | 350 | 13 | 19 | 12 | 105 | 1 |
| Unseen contours 111 | 39 | 2 | 11 | 6 | 52 | 1 |
| New graphs 42 | 8 | 2 | 4 | 3 | 25 | 0 |

The two smaller rows overlap and are included in the first. To distinguish necessary changes we then minimized the missing choices for one family at a time while allowing all options for the other. If both minima are positive, every feasible solution needs additions on both sides. If both are zero but the joint minimum is positive, changing either side alone can suffice with a different assignment.

| Reachable only by adding options | Panels alone required and sufficient | Pairs alone required and sufficient | Either suffices | Both necessary |
|---|---:|---:|---:|---:|
| All 136 | 1 | 22 | 1 | 112 |
| Unseen 69 | 0 | 13 | 0 | 56 |
| New 32 | 0 | 5 | 0 | 27 |

## Where structure stops helping

We independently minimized distance for each instruction criterion. A selected bundle could take any matching command vector from the original training bank, with its fixed medians. This is a different assumption from the [single address vote](seam-probability-results.md). It allows an evaluator to select a vector but requires all parallel stitches to agree with the same training vector.

| Criterion | All, emitted options / dictionary | Unseen, emitted / dictionary | New, emitted / dictionary |
|---|---:|---:|---:|
| Signed sewing order | 363 / 499 | 41 / 110 | 10 / 42 |
| Also all types | 355 / 494 | 38 / 106 | 8 / 39 |
| Also donors | 344 / 493 | 38 / 105 | 8 / 39 |
| Also within 3 mm | 135 / 180 | 4 / 17 | 0 / 3 |

All counts use references and give availability bounds. Neither coordinates nor final garments are being evaluated. The original four lists added only two new orders by recombination, below the four required to focus on assembly alone. Of the 32 remaining new designs, 28 require at least three new groups. We therefore [test coordinated alternatives](option-ratio.md). The median command bank independently restricts numerical success. Even for an optimal structural search the [continuous parameter study](ordered-dictionary-results.md) is relevant to that restriction.

## Replay on the research server

Use the single-thread CPU environment and paths of [the four-list study](length-before-links-results.md), with the earlier [dictionary](ordered-dictionary-results.md) and [selection](seam-probability-results.md) outputs intact. Witnesses remain private. The chart reads only public counts.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_option_distance.py tests/test_option_ratio.py
twice scripts/audit_option_distance.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_option_distance.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_option_distance.py
```
