# S448. Selecting a legal layout by expected errors on individual seam instructions

[Height](height-routing-results.md) selected eight of 42 unfamiliar multigraphs and six signed sewing orders. [Feeding instructions back into coordinates](draft-feedback-results.md) left the graph unchanged. The current layout objective adds local log probabilities of entire boundary masks and entire stitch bundles, after summing out the operation labels. A single uncertain endpoint can split mass between many bundles even if their other instructions agree.

## Decision rule before inspecting outputs

Use exactly the same frozen Height network, 10,000-image vocabulary, 500 development images, solver constraints and seed. At each independent slot normalize over all its alternatives, including the empty alternative and the separate role refinements. For a panel option the set of items is its boundary indices. For a connection the items are pairs of named indices including flip. In the typed variant an item also specifies equality, ease or gather, and donor side when directed. Merge the two gather size classes only for comparing roles. Do not average their amounts. Choose one existing refinement and retain its training amounts.

For item u let p(u) sum the local probabilities of alternatives containing it. The expected size of the symmetric difference between candidate C and a sample from the local distribution equals a constant plus the sum of 1 − 2p(u) over u in C. This gives a linear score even when the network's local distributions are mutually inconsistent. Enforce the original constraints requiring exactly one partner per occupied index, at least one stitch and the panel token budget. For every bundle take the highest utility refinement before the integer solve. Break ties by original logit, then order. Use a 1e-8 multiple of local normalized probabilities for numerical tie breaking between structural choices. The local probabilities are predictions, not a coherent posterior over feasible garments. This is a surrogate loss. It need not optimize whole-design accuracy.

* Height uses archived predictions.
* Edge minimizes expected edits of panel indices and stitch pairs. It selects the usual most likely refinement.
* Late uses the Edge layout and selects the best directed refinement on each chosen bundle.
* Joint selects the layout and directed refinements together by the typed edit criterion.

Only the last contrast against Late tests whether predicting relations at layout selection helps. The candidate menus restrict all four arms. No reference enters generation. Record failures, retain all attempted inputs and use the original independent topology and named command checks. The named check requires the 3 mm amount tolerance. Also count missing and extra named stitch pairs with wrong role or donor charged as one deletion and one insertion, using the named role checker, which ignores flips. Record actual agreement with flip separately. Neither score checks coordinates.

## Evaluation and next step

The primary topology endpoint is the 42 unfamiliar multigraphs. Use signed sewing order as a safeguard. Require at least two more recovered graphs than Height, more than Edge, at most five fewer signed orders across 500 than Height, and at least as many complete named programs as Late before spending additional compute on new drawings. Report all 111 unfamiliar contours and the original 26 common stitch-count misses. Report paired gains and losses and clustered intervals for all 500. Include address edit counts regardless of passing this gate. Check whether better local accuracy is accompanied by better whole-pattern recovery. A negative result with identical Edge and Joint plans would implicate lack of effective intervention. If many plans change, measure how often the changes damage correct graph counts. First eight and replay, then full and replay. Keep E1 frozen.
