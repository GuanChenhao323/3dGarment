# When the correct sewing graph is available but scores too low

[Protocol](cover-votes.md) · [Error decomposition](bundle-count-audit.md) · [Subsequent score diagnostic](cover-score-bound.md)

The image-conditioned [balanced Typed planner](panel-context-results.md) produced a structurally valid plan for each of 500 development images. We kept its generated panel names, network weights (seed 1212) and operation reader fixed. We tested whether pooling votes across compatible plans improves the sewing graph. The primary rule changed two named predictions in 500 images and none on the 42 unfamiliar graphs. It missed the prespecified gain of two on those 42.

## Which errors can a different plan fix?

The 111 images with unseen signed contours include 42 with a multigraph absent from training. Of those 42, the model recovered exactly the right panel names for 21. On 16 of these it predicted the wrong number of stitches, ten short and six over. Seven changed only which distinct panels touched. Four changed only the number of stitches on existing pairs. Three changed both self seams and counts on existing pairs. Two changed both neighbors and counts on existing pairs. Two more designs had the right total despite changed neighbors. See [counts](../reports/bundle_count_sources.csv) and [combinations](../reports/bundle_count_mix.csv).

## Candidate availability and actual decisions

Each alternative has to assign every available position exactly once, either to a mask or to a seam. Fixed preserves the predicted adjacency between distinct panels. Open frees it. Both can change loops. For each named graph we add the weights of its compatible realizations and return its best realization if the graph wins. Scoring permits a consistent renaming of panels. A graph match alone does not verify contour order, coordinates or the sewing instructions.

| Nested development subset | Original graph correct | Fixed list contains a match | Open list contains a match | Open T=1 correct | Open T=1 complete ordered instructions |
|---|---:|---:|---:|---:|---:|
| All 500 | 318 | 343 | 368 | 318 | 111 |
| Unseen contour, 111 | 33 | 44 | 47 | 33 | 2 |
| Unseen graph, 42 | 4 | 9 | 11 | 4 | 0 |
| Correct named panels, 21 of 42 | 3 | 8 | 10 | 3 | 0 |
| Wrong total, 16 of 21 | 0 | 5 | 6 | 0 | 0 |

The two list columns use references after sealing predictions. They count images with at least one matching multigraph. They describe opportunity under a perfect selector. Only five of the six Open matches in the last row agree on the original names.

The 41,892 Fixed and 39,690 Open plans yielded respectively 1,311 and 2,697 distinct named graphs summed across images. The 128-plan limit, 2,000-node limit and queue exhaustion accounted for 264/23/213 Fixed and 223/71/206 Open stops. On the 42 unfamiliar graphs only one Open queue exhausted. The two truncated lists need not be nested. Every selected program was valid under the structural checks.

At T=3, Open gained two graph matches and lost one over the 500, a change of +0.2 percentage points (paired 95% bootstrap interval −0.4 to +0.8). Fixed gained one and lost one. No method gained or lost a complete ordered program. On the 42, every method recovered four multigraphs, four oriented orders, three signed contours and zero complete ordered programs. We retain T=1 as the primary result.

[Candidate lists](../reports/cover_vote_menus.csv) · [All outcomes](../reports/cover_vote_scores.csv) · [Paired changes](../reports/cover_vote_effects.csv)

## Can better search alone rescue these named graphs?

For diagnosis only, we supplied the reference seam count for every named pair on a correctly predicted panel set. A constrained optimization over the entire learned structural vocabulary found a legal realization for every named error. With only the top eight choices per group plus the original choices, 15 of the 16 wrong totals remained feasible. These reference-assisted witnesses never enter the prediction scores.

Let d be the original plan score minus the best feasible score for the required named graph. A list of at most 128 plans containing the original gives that graph at most 128 exp(−d/T) times the weight of the original plan alone. We exclude a win when the solver's lower bound on d exceeds T log(128) by more than 0.0001. The table uses the full vocabulary.

| Population | Named errors on correct panel sets | Feasible | In Open list | Excluded at T=1 | Excluded at T=3 | Median d |
|---|---:|---:|---:|---:|---:|---:|
| All 500 | 85 | 85 | 47 | 71 | 46 | 15.576 |
| Unseen contour, 111 | 32 | 32 | 12 | 28 | 20 | 16.166 |
| Unseen graph, 42 | 18 | 18 | 6 | 16 | 13 | 16.661 |
| Wrong total, 16 | 16 | 16 | 5 | 14 | 11 | 16.661 |

Of the 16, all 11 absent named graphs and three of the five listed ones were excluded at T=1. The remaining two were listed and lost despite an inconclusive bound. Separately, independent group scores already disfavored the target in 14 cases. In two the target had a local advantage that disappeared under joint constraints. Those two partitions measure different properties.

**Decision.** Stop widening the search at this scoring scale. Next, test whether image evidence can distinguish competing feasible multiplicities on the same generated panel set. The [bound](../reports/cover_score_bounds.csv) applies to the exact names, unchanged scores, incumbent and list budget. It leaves open other labelings, larger lists and different learned scores. These repeated development diagnostics cannot establish a gain in free-form geometry, physical sewability or the reserved main comparison.

## Reproduction

Start with the private [Typed environment](typed-links-results.md#replay) and [balanced plans](panel-context-results.md#reproduction). The first block creates new archives, first on ranks 1–8 and 113–120 and then on 1–500. For existing archives use only the second block. Keep the projected features, references and individual plans on the server.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/audit_bundle_counts.py "$star" "$paired" "$refs"
twice scripts/plan_cover_votes.py "${d[@]}" "$star"
twice scripts/grade_cover_votes.py "$star" "$paired" "$refs"
twice scripts/bound_cover_scores.py "${d[@]}" "$star" "$paired" "$refs"
```

```bash
export CUDA_VISIBLE_DEVICES=""
cpu=(nice -n19 "$py" -B)
"${cpu[@]}" scripts/audit_bundle_counts.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plan_cover_votes.py "${d[@]}" "$star" --replay
"${cpu[@]}" scripts/grade_cover_votes.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/bound_cover_scores.py "${d[@]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_bundle_covers.py tests/test_cover_score_bounds.py
```

See the [daily record](../reports/daily/2026-12-20.md) for revisions and archive digests.
