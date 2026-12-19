# Where generated plans lose complete correspondence

[Protocol](typed-gap.md) · [Counts](../reports/typedgap_scores.csv) · [Code](../scripts/audit_typed_gap.py)

For each seed we connected the pre-solve Free drawing to the Typed order test. We reproduced signed sewn order and checked all previously matched and unmatched edge addresses on the graph-correct incomplete drawings. All strata include the same three fits on nested development sets.

| Designs | Drafts | Wrong panel count | Only stitch total wrong among counts | Both counts right, graph wrong | Graph right | Also order and flip | Complete | Both order and complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1,500 | 293 | 239 | 32 | 936 | 904 | 549 | 537 |
| 111 | 333 | 134 | 100 | 15 | 84 | 69 | 14 | 7 |
| 42 | 126 | 57 | 48 | 5 | 16 | 11 | 0 | 0 |

Some geometrically complete drawings fail order or flip. The geometric check ignores flip. Conversely, 11/126 had the right cyclic sewn order and flips on unseen graphs, but none achieved complete correspondence. For all 16 with the right multigraph, matching would require a strictly higher summed panel assignment cost. No choice among tied optima could suffice.

## Conditional on the right panel graph but incomplete correspondence

| Designs | Cases | Panel excess | Edge excess first | Tie | All required edges available | Shift | One exchange | Any cyclic | Arbitrary | Cyclic and correct requests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 387 | 318 | 64 | 5 | 203 | 2 | 79 | 149 | 200 | 14 |
| 111 | 70 | 62 | 5 | 3 | 33 | 0 | 11 | 25 | 32 | 2 |
| 42 | 16 | 16 | 0 | 0 | 7 | 0 | 0 | 4 | 7 | 0 |

No enumeration reached its limit. The first three failure columns use the minimum geometric assignment costs. For the remaining columns we freeze the actual geometry matcher. Invert it to locate every required reference edge in the raw draft. Where all exist, the pulled target is an involution on generated edges. A permutation taking one complete cyclic boundary successor graph to the other can only move each panel to one with the same edge count, then rotate its edges. Requiring the same permutation to preserve the stitch involution gives exactly the cyclic test. Fixing panel names or trying a single transposition before that test gives the two narrower cases. Without cyclic order, equal panel sizes and a multigraph isomorphism suffice since no two stitches reuse an endpoint.

One exchange could restore 11/70 on the 111. This misses the 35-case gate. Even the more general cyclic intervention restores all instructions at most twice. Of 249 graph errors, 234 already differ in at least one count. The next [training intervention](count-balance.md) targets joint count prediction. A correct count is only a prerequisite.

After [interval verification](interval-drawings-results.md), run `twice scripts/audit_typed_gap.py "$star" "$paired" "$refs"` or one full invocation with `--published`. The initial pilot compared tuples to JSON arrays. After normalizing the witness format we reproduced the original aggregate hash f12291ef and discarded the superseded pilot. The current archive typed_gap_v2 has receipts 7f2fccab and 46592b06.
