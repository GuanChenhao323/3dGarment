# Whole-bundle success conditional on the other joins

The [neighbor experiment](neighbor-support-results.md) discarded 11 of
15 reachable family errors at the retrieval step. Shared scalar decoders
also [lost requests](shared-amounts.md). We keep a free drawing and all
stitch pairs fixed and learn which **whole** instruction vectors will
survive a millimetre check. A bundle contains all stitches at a selected
local option of the image planner. No assumption that its amounts agree.

## Blind fit and choice

Reuse the 10,000 training designs, 500 development images, Joint Free
geometry, Typed control, 1,440 projected image values and training fields
from the [previous study](bundle-neighbors.md). For each generated option
use all its training occurrences and one median vector per type from
the frozen bank. Do not prune candidates by image. For each occurrence i
and candidate c, Y[i,c] is one when every instruction has the correct
family and side and the ratio or ease cap passes the original 3 mm
receiver test on i. Candidate order is training-bank medians then training
order, removing duplicate emissions. Ties within 1e-9 use that order.

Fit multi-output kernel ridge regression to this entire success matrix,
with an unpenalized intercept and ridge 1. Score a candidate by its
predicted response, without interpreting this score as a probability.
Use an equivalent dual solve for query weights whose sum is one. Negative
weights are allowed. Compute a Cholesky factor only once per kernel and
option. Output a single winning vector in the original stitch order.
No reference assignments or answers enter prediction.

- Typed is the archived classifier with its original numbers.
- Frequency uses the column averages.
- Plan uses the cosine of binary occurrence vectors of all other active
  seam options. Empty contexts map to zero. These are training structures
  during fitting and autonomous generated structures at prediction.
- Image uses cosine on standardized image values.
- Joint uses (Plan + Image + Plan × Image) / 3, with entrywise product.
- Shift changes only Joint's image to the following development image,
  wrapping at the end. This breaks alignment but preserves the plan.

## Decision before scoring

Run the fixed 16 pilot ranks and require identical predictions on replay.
Then grade all 500 including incomplete matches against frozen independent
correspondence and reference requests. Primary screening contrast is Joint
versus Image on whole-program recovery. Also compare Joint to Plan,
Frequency, Shift and Typed. Report paired gains, losses and paired 95%
bootstrap intervals by design. Count correct individual requests, direction,
nonmodal gathers and the 111 unseen contours separately. Structural maps
on the 177 exact designs, 49 prior misses and 21 family errors are
diagnostic only. No geometry or verification gains follow from this screen.

Advance Joint to the unchanged projection if its whole-program count
exceeds every control. If the simpler Frequency improves over Typed and
matches or beats Joint, test Frequency against the earlier per-position
frequency rule on the same geometry. If Image or Plan alone is best and
exceeds both frequency and Typed, test the respective simpler model.
Otherwise keep the existing generator and identify the changed requests
that prevent a gain. This is an exploratory comparison on reused development
drawings. Reserve E1 and all previous results remain untouched.
