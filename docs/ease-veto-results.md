# Two readers usually agree on the wrong gather

[Protocol](ease-veto.md) · [Selections](../reports/ease_veto_selection.csv) · [Role counts](../reports/ease_veto_roles.csv) · [Garment results](../reports/ease_veto_scores.csv) · [Changes](../reports/ease_veto_pairs.csv) · [Decision](../reports/ease_veto_gate.csv)

The original Interval attachment preserves every Separate gather, so reading its saved final instructions would hide all conflicts. We replayed both heads from frozen features. Their original decisions and the masked attachment matched on all 500 images. Seven designs had at least one gather that the second reader classified as ease. Eight requests changed. The weak-confidence control chose six of the same addresses and the random control chose two. This left 12 distinct new projections.

Among 2,477 predicted gathers, 1,267 lack an original geometric match. Of the remaining 1,210, the reference says plain on 86, ease on 127 and gather on 997. The independently fitted Interval head also predicts a gather on 205 of the 213 non-gather errors. The two networks share features and conditions. Agreement is weak corroboration here. The earlier [location study](gather-location-results.md) used a different denominator and an entire set of signed maps.

| Veto at the same count | Unmatched removals | Plain | Ease | True gather | Signed verified | Signed joint | T2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep | 0 | 0 | 0 | 0 | 111 | 87 | 181 |
| Ease | 4 | 1 | 2 | 1 | 112 | 87 | 182 |
| Weak | 5 | 1 | 2 | 0 | 112 | 87 | 182 |
| Random | 6 | 0 | 2 | 0 | 112 | 87 | 182 |

All counts of removals use the original assignment. The one true gather removed by Ease had a nonmodal reference ratio. Across all designs each policy still recovered 155 nonmodal instructions at the 3 mm criterion after rematching. The same single garment gained signed verification under all three vetoes. There was no new Joint success under Separate or the attached Interval declarations. No arm changed the 184 complete geometric matches in aggregate or the 80 cutting failures. All 500 cases generated and solved. Among four changed compatible streams, Ease and Weak each rescued two excluded seams, Random rescued three, and none introduced a new exclusion. These counts are invariant over shared signed maps.

**Keep Vector.** The stronger joint-recovery requirement failed. With only two images where Ease and Weak choose differently, this comparison cannot establish equivalence either. Next [test raw evidence](gather-risk-ranking.md) from the untied vector lengths and soft operation probabilities before another redraw.

Reproduce with the [original paths](redraw-replay.md), a single CPU thread and the [S128 command](ease-veto.md). Then run `python -B experiments/structure/draw_ease_veto.py "${d[@]}" "${heads[@]}" "$star" "$paired"` followed by `python -B experiments/structure/grade_ease_veto.py "$star" "$paired" "$refs"`.

| Stage | Commit | Full receipt |
|---|---|---|
| Decisions | 2d080698 | bb55acd8db0d27436bfd7b813264681497c105d51288bddef196d421e7b440a2 |
| Drawings | 99cd5521 | 1894c9e7790dc7eb4b6b687e52545c47bd5a18b2de3fd0998f0fa725820418dd |
| Grading | 151be81b | 60ca4ca597281c00663011e5abdb182c9d109dbe507a7ee3be0747d2f2b2f7d1 |

The initial grading pilot stopped before writing a result because the reduced score omitted family counts. The corrected grader reconstructs Separate family counts from the independent trace and cross-checks the original whole-design scores.
