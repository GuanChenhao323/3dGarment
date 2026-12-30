# S334. Learn whether to keep the original amounts or use a shared ratio

In [S333](gather-hit-location-results.md), 18 additional designs admit one common amount. Three original successes require separate values. Test whether one prediction for the garment improves full recovery. Do not condition evaluation on knowledge of any mistake. This is adaptive development on all 500 designs.

## Fit before evaluation

Use the locked S267 source and frozen S330 group vocabulary, training split and standardized 1,440 image features. For each active training design encode its directed variable groups as 1,059 binary indicators. Derive the keep action from the original per-slot medians of the training bank. Verify that each directed group has a unique median. Give keep a positive label if all original medians pass their respective intervals. Give each of 191 ascending .01 grid points from 1.10 to 3.00 a positive label only if it passes every active group. Retain all-negative designs. These are training targets for variable gathers only.

Use separate 96-unit linear, layer norm, GELU, dropout 0.2 paths for image and group indicators. Concatenate both and their elementwise product, then a width-128 GELU hidden layer with 192 binary logits. Use mean binary cross entropy with equal weight per active garment. Match initialization, AdamW at .002 with .01 weight decay, 20 epochs, shuffled batches of 128, seed 334, CPU deterministic. Also train with all direct image features zero. Check a 128-row pilot first. No selection by development loss.

## Independent grade

At inference take the highest logit, preferring keep and then smaller amounts on ties. Apply to the generated S324 AA groups, with no reference access. Preserve all other instructions and addresses. Compare the aligned model to median, zero-image fit, direct image shift by 250, mandatory common amount from the aligned model with keep masked, and the S330 independent visual arm. The structure still depends on the design image in each case. Lock and replay the first eight predictions before all 500. Grade at the frozen original correspondence, using the S330 checker and reproducing its prior scores. Publish aggregate gains and losses including abstentions. Keep 111 unfamiliar contours and 42 unfamiliar graphs as secondary breakdowns.

Require at least five net full programs over median and strictly more full programs than the zero, shifted and independent predictions before spending a new geometry pass. Mandatory sharing diagnoses the keep decision. Report paired cluster intervals as in S330. Only a positive 95% lower bound against median supports a clear improvement here. A failed gate ends this fixed-feature amount branch for now. Return to initial transfer failures and separate missing graph support from ranking or assignment failures. Keep E1 and all formal splits intact.
