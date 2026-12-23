# S91. Can anonymous graph diversity recover missing proposals?

[S90](regional-panels-results.md) recovered only three of 42 unfamiliar target graphs even with reference selection over all aligned top-four lists. A free edge change or a renamed panel can consume a list position without changing the connections between panels. Change what the search excludes after finding a valid assembly. Keep scores and the first proposal fixed.

## Information and comparison

Rebuild the S90 Global image score with the original 10,000 training images and 3,318 local states. Reproduce the leading S90 Global score and plan on every image. Keep S85 operation inference on that same input. Use training graphs alone to decide whether each proposal is familiar. Do not use target structure, familiarity, values, or geometry for any evaluation input during prediction.

Enumerate up to 32 distinct **named** multigraphs with S63 integer search and the same 20,000 node ceiling. Keep the highest scoring panel assembly for each. Each named neighborhood contains the multiset of partner slots and the slot's presence. Both occurrences of a self stitch count. Deduplicate these outputs up to multigraph isomorphism, including loops and multiplicities. Use an invariant bucket and exact graph isomorphism for deciding identity. A failed or short enumeration remains in the denominator. All graph policies below have the same internal search. The previous cyclic search returns four directly and can be cheaper.

- Cyclic is the sealed S90 Global four.
- Named takes the first four distinct named graphs.
- Anonymous takes the first four distinct anonymous graphs.
- Reserve keeps the first anonymous graph, then fills enough places in score order to include the first two distinct graphs absent from training if available, counting a novel first choice. Fill the remaining places by score with no duplicates. Keep the original order among included graphs.
- Shift applies Reserve to the layout objective 250 ranks away and reads commands at the correct image. This control cannot guide selection.

Reconstruct every returned plan and check the independent image reader. Seal the first 16 and then all 500. Keep private search records with ranks, scores, uniqueness, novelty, visited nodes and stop reason. Count the number of distinct anonymous and unfamiliar graphs actually returned. No inference arm sees which of the 500 images are among the 42.

## Independent checks and decision

Verify novelty with a separate multigraph representation. Verify the first output against the sealed S90 control and the cyclic metrics against the S90 grades. Score the first and any of four outputs for each development design, including short or empty lists. Report 500, 111 unfamiliar contours and 42 unfamiliar multigraphs, with paired changes and descriptive group bootstrap intervals. Also measure graph coverage somewhere among all 32 as a reference-only bound.

Advance Reserve as a proposal method only if its four cover at least three more unfamiliar graphs than Cyclic, exceed Named, Anonymous and Shift there, lose at most five net graphs and at most five exact boundaries relative to Cyclic on 500, and all searches reach the requested count or certify exhaustion. Test Anonymous separately if it adds at least three over Cyclic on the 42, beats Named there and passes the same full-set loss and search limits. Top-four availability cannot establish an autonomous single prediction. If fewer than half the 42 occur anywhere among the 32, stop rearranging this candidate pool and prioritize changes to graph scoring or construction. E1 stays separate.
