# S465. Can the generated seams express the observed edit?

On the [S464 interventions](query-gather-response-results.md), a preselected query reached 39 of the 152 edits with a change in actual arc-length ratio. Before learning who should respond, bound how often such a learner could identify every affected gather. We do not ask another question. This is a reference-assisted diagnostic of the generated layout.

## Unit and scope

Reuse the two archived endpoints of S464 on 111 designs, 165 changes, and all responding changes separately. Preserve the current query and all named addresses. Require the complete edited set within one original prediction per design, with no substitution across predictions. For each edit with any response, record the following nested tests.

* Active means the frozen query is among the affected directed gathers. Inactive edits fail under this interaction. Also count edits with at least one possible variable-gather seed when the reference can identify its location.
* Variable requires that every affected directed seam is available in the predicted variable gathers. Count separately those with the fixed query active. In either case the reference chooses the subset. Compare the latter against S464's Tied exact recovery, and against the loss from having the wrong question while Variable holds.
* Gather permits a fixed multiplier at the correct donor. Direction permits either donor on a predicted gather. Pair permits any operation on the same two named edges. Endpoints requires the correct two named edges to be sewn somewhere, allowing re-pairing. Slots requires both edge indices to exist. Panels requires the panel names only.
* In parallel, compare the multiset of affected panel pairs to the predicted panel adjacency with multiplicities, dropping edge indices. Preserve panel names and distinct stitches. Require only enough connections for the affected set. This is necessary for addressing without new panel links under these names and is insufficient for cyclic order or an executable garment.

Count each responding edit once at its first passing stage. Record distinct designs, extra edits and per-edge losses, separately on active queries and across the entire responding population. Report the 42 unfamiliar graphs within the 111. Repeat the S464 checks on both endpoints and verify their exact counts before interpreting the result.

## Decision

For the actual arc ratios, if the number of active edits recoverable by better filtering alone beyond Tied is smaller than the number of inactive edits with all targets already available, prioritize learning to expose multiple possible control groups over improving a single query. Otherwise prioritize recipient prediction. Only test a recipient model at fixed predicted variable gathers if they cover at least half of the 152 responding edits with a freely chosen seed. If coverage falls short, first localize which relaxation restores at least half. Compare adjudicated membership to physical response without using response data in any autonomous prediction. The matching relaxation alone is not evidence for generalization, correct editing or feasibility. Pilot the first eight, replay, then all 111 and replay on the server.
