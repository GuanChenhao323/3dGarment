# Can an executable second proposal recover missed designs?

Geometry with Procedure and Program with Emitted [each verify 76 of 500 development designs](paired8-results.md). Their union is 91, with 15 successes unique to either method. The reference chooses that union. A usable rule needs to identify when to switch without seeing a target.

## Decision before grading

Use both archived image generations per design and their existing 10 mm bounded projections. Keep every rejection. Each candidate has its own panels, stitches and directed operations. A usable solution has a valid generation and successful solver. An accepted solution also passes structural checks, has no cutting failure, contains at least one operation and satisfies every one of its own operations within 3 mm after projection. Use no reference or validation labels, independent assignment, image identity features, or outcome-based threshold tuning. Commit the rule before applying it. Reproduce the first eight choices in all 500 before joining any grades.

Start with Geometry and its Procedure lookup. Prefer Program only if it alone is accepted or the initial solution is unusable and Program is usable. On all other ties retain Geometry. Evaluate these interventions on the **same two generated drawings**.

* Fallback switches only on an unusable Geometry solution, using Program with Procedure.
* Lookup tests both drawings with Procedure. Native uses the program adapter's emitted instructions for testing and returning its drawing. Geometry always retains Procedure.
* Frozen uses exactly the Lookup decisions and replaces Procedure with Emitted on selected Program drawings. Reverse holds Native decisions fixed and returns Procedure on Program. These crosses measure whether changing the decision or changing the executed instructions explains the difference. They can require additional projections.
* Repeat Lookup and Native with Program priority. Report the three individual solutions separately. Oracle results are counts of cases where at least one arm succeeds at a given endpoint.

Every two-drawing comparison uses two adapters. Both main arms require the same generations and one projection per drawing. Neither arm is a single-generation baseline. No fresh inference, additional training or change to the reserved E1 protocol. Both candidates can receive procedural supervision. The second generator was trained with instructions even when evaluated with lookup. This experiment tests use of the emitted content given those drawings.

## Independent evaluation

After sealing choices, join the existing per-design independent grades using source hashes, including all invalid states. Report actual rejection, no match, complete initial assignment, T2, Strict, Verified, Joint, own satisfaction, T1 failure, matched seam changes and mean IoU and stitch F1. Trace the two original sets of 15 successes and the common 61. For each unique set separate incomplete assignments, length failures and other verification failures on the losing side. Include unseen signed contours and novel multigraphs. Use the same 500 development designs and 325 target contour clusters. Resample designs or whole clusters in pairs 10,000 times with seed 1212. The intervals are descriptive.

Advance Native as a two-proposal method only if verification exceeds both single generators and Lookup, with positive lower design and cluster bounds versus Lookup, no fewer Joint successes, no more cutting failures and no loss above .005 in mean IoU or F1 relative to any of these controls. Require at least one verified novel multigraph for a transfer claim. If both policies beat a single generator but Native ties or loses against Lookup, attribute any shared gains to the extra drawing and selection. If the switch misses most of the 15 Program-only wins, determine whether the first drawing passed its own checks despite a wrong correspondence, or the second failed its own conditions. A success on an incomplete mapping cannot count as Verified.
