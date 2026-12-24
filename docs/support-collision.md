# Can the outline distinguish panels with the same vertex supports?

Use the [previous coverage test](support-coverage-results.md) only. Among its 58 positive-gap designs, freeze the 57 unordered disagreement links whose two reference vertex supports differ by less than 0.001 mm RMS and whose exchange changes adjacency. Compare with the 112 remaining links on the same designs. Use the archived permutation, fixed panel order and reference geometry only. No new model output, matching or rescoring.

Measure three properties on the reference pair.

1. Recompute the same 16 box-centered supports on the evaluator's flattened sewing lines (0.1 mm tolerance), including curve interiors. Record RMS separation over 1 mm.
2. Compare the centroid-aligned outlines using symmetric mean point-to-segment distance. Query points every 1 mm along the boundary, up to 4,000 per panel, against the entire opposite polyline. Unlike point-to-point Chamfer, this removes the target point phase from each direction. Count pairs exceeding 1 mm, pairs between 1e-6 and 1 mm, and pairs at or below 1e-6 mm. The last group means negligible discrepancy under this approximation, without asserting analytic equality.
3. Record the original matcher's symmetric point-to-point Chamfer at 2 mm spacing for context, including cases above 0.1 mm despite negligible segment distance. Count the designs affected as well as the links. Distances are for panel identity, unrelated to the seam pass threshold.

If most of the 57 links separate by over 1 mm under curve support, consider supervision on flattened boundaries. If most separate by outline distance but fail the support threshold, prioritize concavity-sensitive features. If most have negligible segment distance, investigate ambiguous geometric assignment with fixed reference labels and avoid training a network to introduce artificial shape differences. Otherwise retain the existing training comparison. This selected diagnostic cannot license a change to the main evaluator.
