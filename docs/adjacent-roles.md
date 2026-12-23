# S94. Predict a command from both sides of the generated seam

[S93](full-readout-results.md) found that a perfect choice of panel states still loses 33 of 38 supported unfamiliar layouts at the operation type. The old image reader predicts an indicator for each address and directed role even when the address may be absent. Test whether estimating the **role conditional on a proposed seam** helps, and whether adjacent edge information adds anything beyond conditioning on presence and panel size.

## Frozen inputs

Use only 10,000 training programs, the original S90 Global image regression weights and the sealed S92 Flat, Reserve and Star layouts. Preserve every slot, edge, pairing, flip, score and rank. Use the S85 address of ordered slots, ordinal and flip and the same training median for each directed role. The signed codes are equality, two ease directions and two gather directions. Never use a reference program, coordinate or target receiver length in prediction. Fit one set of tables and score both the 16 pilot and the 500 development inputs, requiring exact pilot replay. Predictions must be sealed before scoring. Count all inputs and retain short lists without backfilling.

## Conditional reader

For each address estimate role frequencies over its occurrences. Refine these probabilities by conditioning successively on

1. the two panel edge counts and number of stitches between those slots
2. the ordered previous and next edges on both panels, marked free, returning to the same panel, going to the opposite panel, or going elsewhere, including flip
3. the same neighbors with their exact partner slots and flips.

Each refinement uses observed counts plus 12 pseudo-observations distributed like the previous level. Unseen keys inherit the coarser distribution. Offsets wrap on each panel and self-stitches use the positive ordinal side first. No command label is used as an input feature. For the chosen depth d let P be this fitted prior. Predict scores for a proposed context x by

    P(x) + sum over training designs containing the address of w(image,i) [onehot(role_i) − P(x_i)].

This is a regression on residuals from an in-sample structural fit. It does not require interpreting signed kernel weights as probabilities. Select the supported role with highest score after rounding to nine decimals, preferring smaller codes on ties.

Compare Original (sealed S85), Address (depth 0), Size (depth 1), Adjacent (depth 3), Structure (depth 3 without residuals) and Shift (depth 3 with only the residual query shifted by 250). Structure still sees a layout generated from the correct image. Adjacent versus Size isolates the addition of local edge information, while Address tests the effect of conditioning on presence alone. The [rooted reader](rooted-reader-results.md) used anonymous component traversals. [Late consensus](late-port-reader.md) constrained the complete panel states. This study tests a local conditional correction to a fixed image predictor.

## Decision before reading outcomes

Primary endpoint is number of 500 **first Flat** outputs with all operation kinds correct under one anonymous cyclic correspondence. Also check first Star and availability over Flat16, Star4×4 and Reserve4×4. Regrade the original instructions, check S92 and bound each success by S93. Layout errors cannot pass. Count exact layouts, all kinds, all directions and complete numerical requests under S85's 3 mm test. Report 111 unfamiliar layouts and 42 unfamiliar graphs separately, paired gains and losses and descriptive group bootstrap intervals. Unfamiliar subsets overlap and are too small for a separate adoption test.

Advance Adjacent to a coordinate trial only if it gains at least five first Flat kinds over Original, beats Size and Address there, has at least as many first directions and numerical successes as Original on both Flat and Star and gains at least three first numerical successes on Flat. Attribute a gain to image residuals only if it beats both Structure and Shift on first Flat kinds. If types improve without numerical transfer, separate role fixes from amount errors before invoking the solver. If types fail to improve, evaluate the same trained predictors on supplied label-free layouts to distinguish reader error from layout error. Development screens cannot substitute for the held-out test.
