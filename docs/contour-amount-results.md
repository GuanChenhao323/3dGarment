# What can a generated role tell us about the number on a seam?

[Single-answer protocol](contour-conditioned-amounts.md) · [Numerical support](contour-amount-support.md) · [Mixture bound](amount-hull.md)

The 8B Program adapter generated the same boundaries and partners in every comparison. All experiments reuse the 500 development inputs. Of these, 32 failed generation and 126 had a complete nonempty correspondence with the reference. The remaining 342 returned a drawing with an incomplete correspondence, including 11 without a single match. Every complete-set count below retains the full denominator of 500. This is a numerical readout study on the model's own drawings. None of the new rows is a separate image generator.

We froze the discrete operation and donor provided by either the generator (Emitted) or the training address table (Procedure). The two numerical estimators share an index of 77,669 directed observations among 301,662 stitches on 10,000 training designs. Frequency chooses the training number covering the most training intervals at 3 mm. Contour weights those intervals by the proximity of both pre-solve arc lengths. Computation uses a weighted sweep over sorted candidate values. The solver starts from the original 8B drawing each time. There were 1,061 new projections after accounting for identical requests on the same drawing. The original 10 mm L1 limit per vertex, independent reference transfer and final rematching are unchanged.

## Why a discrete success can disappear at the numerical test

On the 126 completely matched drawings Emitted recovered every operation and donor on 96 images and Procedure on 83. A [separate study of repeated generated graphs](paired-program-peer-results.md) identified 185 unordered pairs with mutually incompatible target instructions at the same generated addresses. Emitted got every type and side right on both garments in 41 of those pairs. These pairs involve just 29 different images. A correct role on each design need not be the same role on both designs. The numerical question is whether each prediction satisfies its own target.

![Instruction recovery and pair coverage](../paper/amount_hull.svg)

None of the four individual estimators recovered the complete numerical requirements on both sides of any of those pairs. Even allowing a different source to supply each stitch, at most one pair can pass using these four numbers. The figure reports instruction agreement before applying geometric verification.

## Support and ranking

[All candidate counts](../reports/carc_support.csv). We held the type and donor fixed. After selecting one number we removed the training observations already covered, then selected again from the same candidate values. In the table a larger menu permits the reference to choose independently per address. Only width one represents unaided prediction. The Procedure counts in the pair columns use the same 41 pairs selected by Emitted role correctness.

| Role source | Reader | One number | Two | Four | Full training pool | Unrestricted | Pairs at four | Pairs with full pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emitted | Frequency | 72 | 75 | 78 | 89 | 96 | 11 | 21 |
| Emitted | Contour | 72 | 75 | 77 | 89 | 96 | 6 | 21 |
| Procedure | Frequency | 68 | 70 | 72 | 80 | 83 | 5 | 7 |
| Procedure | Contour | 69 | 71 | 72 | 80 | 83 | 3 | 7 |

The full training pool is the first supported address group for the frozen role. A different pool could contain different numbers. On Emitted roles the gap from 72 to 96 partitions into 17 programs that have an acceptable training number at every stitch but fail with the top prediction, and seven that lack at least one acceptable number in the pool. Four Frequency choices retain only 11 of the 21 possible pairs. These counts give separate reasons to reconsider the candidate ranking and the numerical support.

## Which numbers are beyond interpolation?

Consider a stitch whose predicted type and donor are correct. Denote the proposed numbers by $v_i$ and the reference acceptance interval by $I$. Any convex combination is in $[\min_i v_i,\max_i v_i]$. Conversely, if this interval intersects $I$, the closest point in the interval to the target is acceptable. It is the linear interpolation between the two extremes, or the common value when they coincide. These choices can be made separately for every stitch. This proves an exact ceiling on complete numerical recovery for this class of estimators. We [verified each interpolation](../scripts/bound_amount_hull.py) using rational arithmetic on the stored numbers. A shared network may achieve less.

We considered [all 15 nonempty subsets](../reports/carc_hull.csv) of Emitted (E), a clipped and rounded readout of the original directed arc lengths (M), Frequency (F) and Contour (C). The full convex range could recover 84 programs and 17 pairs. Dropping Contour leaves 83 programs and the same pair count. The training pool and the convex range are different sets of numbers. Neither test imposes an additional requirement that the chosen operations can be geometrically executed.

On the 96 role-correct designs, [35 of 155 gather requests and four of 127 ease limits](../reports/carc_range.csv) were outside the range of all four estimates even with tolerance. Nineteen gathers required a higher number and 16 a lower one. All four missed ease limits required lower values. These are distinct drawing-address occurrences. Restricting to the 29 designs involved in the selected pairs leaves 27 missed gathers and four missed ease limits. The 17-pair ceiling falls below the threshold of 21 for training a convex gate. We stop that approach. The bound allows extrapolation and new predictors to be studied separately.
