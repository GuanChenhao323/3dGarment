# Predicting a sewing plan from an image and a partial plan

## Why now?

[Amount-only prediction](scale-reader-results.md) had zero opportunity on the 42 unfamiliar multigraphs because none of the three autonomous Typed outputs recovered all operation types. The [dictionary diagnostic](ordered-dictionary-results.md) admits the required directed types on 39 of them if a reference selects all choices. Can predictions communicate *before* committing to one construction?

[MaskGIT](https://arxiv.org/abs/2202.04200) learns to complete masked tokens and iterates from its own predictions. [SewFusion](https://arxiv.org/abs/2609.23548) makes discrete topology a separate prediction problem from panel geometry. Here the context is an unordered subset of predicted boundary masks and links with directed operations. We use a pooled embedding and two passes of the existing constrained planner. The second pass may even change a high-confidence assignment if the other decisions make a different cover score higher. No garment-specific prompt, reference structure or image from a different garment enters prediction.

## Fit

Retain the [Typed](typed-links.md) archiving, training and development split, 1,440 image features, fixed named slots, 3,050 structural choices, operation vocabulary, median amounts, initialization seed 1212, AdamW, clipping, batches and 18 epochs. Use 128 training examples for the two-epoch pilot, then 10,000. Each training row has probability one half of having no hints. Otherwise reveal each slot independently with probability one half. Pool the revealed choice embeddings (including absence) divided by the square root of their count, project to 192 channels and add to the last hidden pre-normalization features. Compute cross entropy only on unrevealed slots, normalized by their expected inclusion probability conditional on the mask regime. Hold image, architecture, parameter count, dropout, reveal masks and batch order fixed across three fits.

- Typed uses true operation vectors as targets and as part of the visible links.
- Shuffled uses the original within-structure permutations as both targets and context.
- Marginal pools logits within each structural option before the loss and identifies every visible link by the first index of its structural class. Use the training mode on selected structures for operation reporting.

## Autonomous generation and grading

Start from the image with no hints and run exact cover on pooled structural scores. For the second pass, retain as hints half the selected active slots and half the absent slots, rounding down separately, by descending model probability of the selected choice with stable slot ties. Score a Typed or Shuffled choice by its refined probability and Marginal by the pooled probability. Keep first-pass logits for the revealed slots, replace all others by the conditional logits, then solve the entire cover again with the same node cap. No new labels can enter. A first-pass rejection stays rejected. Save both passes and hint identities. Include the original archived Typed fit at seed 1212. Seal ranks 001–008 and 113–120 before all 500. Grade only after full predictions are frozen.

Primary outcome is a complete ordered program including all flips, operations, donor sides and amounts at 3 mm, ignoring free edges as in [Sewn](ordered-instructions-results.md). Also report validity, multigraph, signed order, exact boundary structure, operation type and donor stages, local named hits and complete named instructions. Keep failures in every denominator. Report all 500, 111 unfamiliar contours and 42 unfamiliar panel multigraphs. Report paired gains and losses, 10,000 image and signed contour cluster resamples with seed 1212. These strata overlap. This is a development screen on a reused cohort. No geometry claim follows.

Advance to multiple fits if second-pass Typed gains at least five complete ordered programs on 500 against each of its own first pass, archived Typed, second-pass Shuffled and second-pass Marginal, without losing over five exact boundary structures against archived Typed. Alternatively require at least two novel-graph full programs and at least three additional novel-graph type hits over archived Typed, with no overall full-program loss to that baseline. Otherwise locate the first lost stage and check whether operation and structure predictions actually changed. Do not tune on these 42 designs.
