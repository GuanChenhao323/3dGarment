# Predicting a panel deformation from its neighboring vertices

The [correct-plan intervention](exact-witness-results.md) left 37 of 42 novel and 39 of 42 size-matched familiar designs without complete geometric correspondence. Simply replacing entire contours by local image regression [lost matches](boundary-bundles.md). Test a different use of local training geometry. When a seam changes length, should neighboring vertices follow a characteristic deformation of that panel?

## Inputs and construction

Freeze the 500 development Joint plans and their Free drawings, including predicted edges, partners, curve controls and placements. Only the predicted panel slot and sewn/free mask select a local prior. This relies on the Joint planner's existing slot vocabulary. It allows new combinations and does not establish generalization outside the component library. Read only geometry from the paired 10,000 training designs. Never supply the true validation graph, names, dimensions, matches or operations to inference. No E1 inputs.

For each slot and mask center every training panel at its vertex mean and estimate the population mean m and covariance C of the ordered x,y offsets in mm. Add 9 square mm to the diagonal. Let P subtract the vertex mean for each coordinate. Treat the centered Free prediction y as an observation with variance 100 square mm per component. The 3 and 10 mm scales use the existing tolerance and projection radius as modeling choices, without fitting noise on validation. Compute G = C(C + 100 I)⁻¹, a = m + G(y − m) and H = 100 G. Retain the original center by centering the updated offsets. Use block diagonal H across panels. No validation image enters these statistics.

Fit vertices x to the following objective, with each panel returned to its original center after construction.

    (x − a)ᵀ H⁻¹ (x − a) + Σ (L_d(x) − r L_b(x))² / (9 (1 + r²))

Use zero-sum moves by conditioning H on no translation (for diagonal and isotropic controls too). Use Typed gather directions and multipliers. Other pairs use equality during construction, as in NoEase. Keep all Typed instructions available for final execution. Approximate analytic lengths with the existing 12-point training quadrature and fixed curve controls. Starting at a, solve up to four linearized quadratic subproblems, retaining the original anchor, and choose the best improving step among 1, 1/2 and 1/4. Report failures without substitution. Construction is part of generation with no displacement bound. Measure actual displacement from Free. Any subsequent final solve has its own 10 mm per-vertex L1 bound.

## Frozen comparisons

- NoEase reuses the original two-pass construction.
- Isotropic uses the same new solver with a = y and H = 100 I.
- Diagonal removes off-diagonal entries of C before conditioning.
- Prior uses the full posterior mean with no seam term.
- Equal uses the full posterior with all seam ratios one.
- Full uses the full posterior and Typed gathers.

Seal all proposals before scoring. Use the standard 16-image pilot then replay it in the full 500. Recompute the original geometric matcher for every drawing and count complete correspondence, cut-safe complete correspondence, directed 3 mm failures on matched reference joins, complete clean designs, IoU, stitch F1, unmatched predictions and missing targets. Keep all failures and separately report the 111 unseen signed contours and 42 unseen panel multigraphs. Check paired gains and losses against every control.

Take Full to final execution only if it increases cut-safe complete designs over NoEase, has at least as many as Isotropic and Diagonal, and loses at most .002 in mean IoU and stitch F1 versus NoEase. In addition, require no loss of complete clean designs against NoEase and at least one cut-safe complete gain on an unseen signed contour versus NoEase. These are development screens. If passed compare final independent verification with the same Typed requests and final solver, and test predicted versus equality instructions on common inputs. If failed, use the ablations to distinguish prior bias from solver effects. Do not claim a verification improvement from the screen.
