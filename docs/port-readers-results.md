# More correct sewing orders, no additional complete programs

[Protocol](port-readers.md) · [Reader audit](../scripts/audit_switch_readers.py) · [Reader counts](../reports/switchread_scores.csv) · [Reference-assisted feasibility](port-reach-results.md)

Even with a reference choosing the proposal, planner and reader separately for each design, **only one of 42 novel graphs recovered a complete program**. That design was already covered before any switch. It was recovered on a Marginal plan by the interval readers, including Uniform and Shift. No image advantage can be inferred from the single hit.

| Search space | Correct order | All types correct | All types and directions correct | Within 3 mm as well | Feasible with reference roles and values |
|---|---:|---:|---:|---:|---:|
| Three original plans | 8 | 2 | 2 | 1 | 5 |
| Up to four per planner | 11 | 3 | 3 | 1 | 8 |
| All single changes and original | 16 | 4 | 4 | 1 | 13 |
| Also two disjoint changes | 20 | 6 | 6 | 1 | 17 |

The first four columns use the best available **single** plan and reader for each check. Success requires one consistent cyclic correspondence preserving sewing flips. The final column allows independent reference-assisted selection of each bundle vector and its shared amount inside the training range. These are structural and instruction checks before drawing. All 42 designs remain in every denominator. A design may have several valid correspondences, and each column can use a different one.

Of the 20 designs with compatible order, 14 had no tested reader and plan recovering all operation types. No further design was lost at direction in the union. Of the six with complete directed roles, five failed the numerical check. This comparison does not imply that individual seam directions are always correct. The same figure for all types and for directed roles is an aggregate statement about complete designs. None of the original emitted programs survived. The expanded set admits 17 complete programs with privileged selection, so the observed gap is larger than the three designs ruled out by the training ranges or role choices in that set.

For all single changes, the Joint reader recovered complete directed roles on two designs, Role and Matched on one each. Each achieved one full success, tying both controls. The decision rule failed. Enlarging the search or only refining amounts cannot overcome the 14 design-level type failures above. The next useful distinction is whether the best compatible proposals miss one interchangeable role vector or need several coordinated corrections. Measure this under a single correspondence and keep the original image-only generator as the deployment comparator.

The script checked the same search sizes, ordering, original roles and complete programs as the earlier audit. It recomputed all option predictions from the fixed training bank and image encoders and checked the seed 1212 base decisions against the frozen outputs. It skips instruction assembly on incompatible structures, which receive zero. The scores include every structural failure. The `any` and `union` rows grant reference selection across readers and planners respectively. With the [previous paths](port-reach-results.md) and [interval fits](interval-neighborhood-results.md), run `twice scripts/audit_switch_readers.py "${d[@]}" "$paired" "$star" "$refs"`. A full `--published` invocation checks witnesses and published counts. The pilot and full receipts begin 281f3763 and 252cbe34.
