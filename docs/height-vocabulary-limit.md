# S249. Can better structural decisions alone rescue the new panel graphs?

The [common correspondence study](height-common-maps-results.md) showed that Height produced the wrong stitch count on 34 of 42 novel panel graphs. Changing the correspondence of the existing commands rescued none of the 42. The [ordered vocabulary study](ordered-dictionary-results.md) granted all training choices and required cyclic sewing order with flips. The actual geometric check ignores that order. Test the more permissive case before spending another training run on counts.

## Inputs and diagnostic permissions

Use the same 500 development images and sealed Height proposals and structure grades. Retain all failures. Report incorrect stitch totals by direction and absolute difference and cross with panel counts on all 500, 111 unfamiliar contours and 42 novel multigraphs. In the last subset test a reference-assisted choice of **any** admissible layout from the Height vocabulary. Preserve the original reader logits for this image at all structural options. Recompute them from the frozen checkpoint, reproduce the original selected commands and verify the original named scores. No new fit or reserved images. No current geometric grades.

## Common structural search space

Map each reference panel involved in a stitch to a distinct training slot. Ignore isolated panels and allow renaming, arbitrary edge permutations, orientation of self seams and differences in free boundaries. Preserve every target stitch and its two incident panels, with self joins and multiplicity. Choose one training mask per used panel and one bundle per occupied pair of slots. The bundle must cover exactly the selected sewn ports, each once. Respect the original action and live-pointer limits. A solution has to compile and decode in the original generator. The order and flips in the generated stream need not match the reference. Require every operation and donor to be correct under one assignment of stitches per pair and, in the numerical tests, pass the 3 mm test on the independent receiver. The solver is never given a reference to use in generation. This diagnostic searches for a necessary condition for joint success. It cannot establish geometric feasibility or image predictability.

Compare the following permissions for the very same choice space. Each permission can have its own witness.

- Image uses the highest-scoring operation vector from the frozen Height fit conditional on each chosen structural option, including its original numerical medians.
- Mode uses the corresponding training-frequency choice and medians.
- Any allows an arbitrary training operation vector per chosen bundle, with its original medians.
- Image roles and Any roles keep the type and donor requirements but ignore numerical errors in Image and Any respectively.

Run the first four novel images in frozen order, check replay, then all 42. Use exact-cover constraints, a single solver thread and a node cap. An infeasible result requires a proof of infeasibility under the discrete model. Count unresolved cases separately and in optimistic upper limits. Check every success through the original compiler, emitted lists and an independent stitch assignment. Retain the per-image witnesses and counts in the private research directory. Report the number changing status between the original count miss and count hit sets. Use no successes from these privileged inputs as autonomous results.

## Decision

Pursue a structural change alone for the new graphs only if the unchanged Image reader can recover at least half of the 34 original count misses under this relaxation. If even Any falls below half but Any roles reaches half, the fixed numerical commands exclude that level of recovery, even with favorable structures. Prioritize a representation capable of new amounts. If Any can reach half but Image cannot, prioritize selection of roles and amounts conditional on structure. If even Any roles fails, examine missing local structures and role support. Leave a decision unresolved when the uncertainty from the search cap crosses its threshold. No change to the frozen solver, evaluator or principal claim.
