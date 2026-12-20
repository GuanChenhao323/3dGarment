# Can a stitch recover its operation by matching part of a sewing component?

The [four generated proposals](seam-probability-results.md) contain a compatible signed order on 350 development images. With the original vote, just 183 admit all types and 106 admit the entire ordered program. A [reader indexed by a complete component](rooted-stitch-program.md) can miss when distant features change. The original address table depends on a chosen panel indexing. Test whether a partial traversal transfers operations across different structures before considering another run on generated drawings.

## Isolated question

Use only the first 8,000 entries of the frozen training stream. Fit on 1–6,400 and predict on 6,401–8,000. Keep the last 2,000 training ranks of the [list study](heldout-choice.md), all development designs and the reserved test out of this comparison. For software verification first use 128 examples and predict on the next 16. This is a supplied-structure diagnostic. Every arm receives the reference panels as directed edge cycles with the correct partners and flip flags. No coordinates, images, reference operations or target lengths enter prediction. Preserve the given addresses for evaluation. Use the same training operation vote and log median throughout. There is no selection among alternative matches to the target. Predict all outputs and seal them before scoring each split.

## Representation

Start the queue with the two sewn endpoints of the queried stitch. At each visited endpoint record the panel's discovery number, sewing flip, the indices of its successor and predecessor in **sewn order** and its mate, assigning indices in that order at first discovery. Record the gap to the next sewn edge around this panel. Read from both starting orientations. At each cutoff orient the relation by the lexicographically earlier traversal. Skip tied signatures in both training and prediction. Where all available levels tie or are absent, return equality. Use the observed key with the largest number of visited endpoints among 4, 8, 16, 32, 64 and the full component. Mark component completion explicitly. These cutoffs count visited endpoints, not graph distance.

- **Gap** records only the presence of an unsewn interval. This is the primary method.
- **Count** records the exact number of free edges in the interval. **Bare** omits this information. **Ends** uses Gap with only the complete component and the first four endpoints.
- **Rooted** uses the existing component, local panels and words reader, including its original symmetry handling. **Named** uses the original training address vote, including panel slots and absolute edge indices. Both are fitted anew on the identical prefix.

Test consistency under independent panel rotation, renaming, reordering, endpoint reversal and stitch permutation. Test a free-edge split and distinguish cyclic reversal from rotation. Validate votes against the existing training functions. Store the chosen level by query and predictions privately.

## Measures and decision

Use all 1,600 supplied patterns. Separately report those whose complete sewn order with flips has no training occurrence after removing every free edge. Retain isolated panels. Use exact anonymous contour keys after this deletion. Score complete type assignments, complete directed roles, and complete commands at 3 mm on the supplied receiver lengths. Measure type, role and numerical hits on individual seams too. A rejection counts as failure. Report paired gains and losses, and percentile intervals from 10,000 bootstrap samples of target sewn-order groups. Report how often intermediate prefixes are used.

Test transfer on autonomously generated candidates only if Gap recovers at least eight more complete directed assignments on 1,600 than both Named and Rooted, beats Ends on the same endpoint, gains at least three directed assignments over Named on unfamiliar orders and preserves Named's complete numerical count overall. Count and Bare are diagnostic controls, not alternate winners. If this fails, distinguish over-specific keys or orientation ties from the inability to select a supported operation. Report this screen as exploratory. It cannot prove a gain on generated drawings or establish novelty outside the component library.
