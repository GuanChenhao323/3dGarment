# How much of the stitch deficit disappears after joining segments?

[Protocol](continuous-contacts.md) · [Counts](../reports/contactruns_counts.csv) · [Audit](../scripts/continuous_contacts.py)

Of the 76 unseen-contour misses in fit 1212, **five** have equal totals after merging continuous contacts. Only two agree on sewn order. One of those also agrees on free slots. Neither agrees on operation types under directed grouping. The prespecified threshold was 38 reconciled totals. Of the 76, 44 disagree on panel count and 64 on the number of distinct external panel pairs. These two sets overlap. Neither count changes when stitches on the same panel pair merge.

| Cohort | Fit | Wrong totals | Equal after joining | Also sewn order | Also free slots | Directed order with roles among sewn recoveries |
|---|---:|---:|---:|---:|---:|---:|
| All 500 | 1212 | 180 | 16 | 13 | 8 | 6 |
| Unseen 111 | 1212 | 76 | 5 | 2 | 1 | 0 |
| Unseen 111 | 1214 | 82 | 3 | 2 | 1 | 0 |
| Unseen 111 | 1215 | 75 | 6 | 3 | 1 | 0 |
| Novel graph 42 | 1212 | 35 | 3 | 2 | 1 | 0 |

The final column uses the structural order gain subset, then recomputes chains with role boundaries. The subsets overlap across fits and the 42 are included in the 111. These are fixed generated drafts on development images. This extends the [earlier paired diagnostic](paired-runs.md) to the Typed drafts and direction-aware grouping. It tests one definition of continuity. It cannot rule out a learned many-to-many correspondence or changes to panel boundaries. The [original program scores](joint-command-choice-results.md) remain unchanged. Next test whether image evidence can help select a coherent set of panels and their partners.

## Replay

Use the [Typed paths](typed-links-results.md#replay) and the archived command verdicts and forest drawings. Run `scripts/continuous_contacts.py "$star" "$paired" "$refs"` with the project interpreter, first with `--first`, then without, then with `--published`. All raw order and role flags must match the archived per-design verdicts.
