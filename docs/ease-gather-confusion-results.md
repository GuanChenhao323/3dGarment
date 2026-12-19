# The swapped instructions usually admit different lengths

[Protocol](ease-gather-confusion.md) · [Measurements](../reports/easeflip_scores.csv) · [Replay code](../scripts/audit_ease_gather.py)

Keep only stable directed panels with ease confused for gather or the reverse and no other type confusion. Each entry counts a generated stitch once per design and seed, including parallel stitches and self joins. The strata are nested. A panel can have multiple affected stitches and adjacent panels can share a stitch. These are repeated observations of development designs.

| Stratum | Panels | Stitches | Donor reversed | Both near 1.10 | Disjoint | Gap >3 mm | Current both pass | Prediction only | Reference only | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 424 | 574 | 206 | 31 | 536 | 500 | 14 | 308 | 36 | 216 |
| Unseen contours 111 | 128 | 185 | 53 | 0 | 185 | 174 | 0 | 100 | 6 | 79 |
| Unseen multigraphs 42 | 39 | 58 | 10 | 0 | 58 | 58 | 0 | 24 | 4 | 30 |

Disjointness uses the **reference receiver length**. The last four columns instead use both lengths from the final predicted solution. The archived independent residual decisions matched throughout. On unseen contours even the 132 errors preserving the donor admitted disjoint intervals. Only 100 of the 185 met their own instruction, so self-consistency cannot diagnose the operation and other constraints can prevent even that. The material difference is measured under the [harvesting convention](ease-semantics-results.md). There is no independent evidence here for the physical intent of a tailor.

The registered union contains 185/185 observations in the primary subset, against 559/574 overall. Continue with blind operation selection. Replay after the [type audit](panel-kind-errors-results.md) with `twice scripts/audit_ease_gather.py "$star" "$paired" "$refs"` or `--published` on the full archive. Pilot and full receipts begin 1ae79525 and c33c39bb.
