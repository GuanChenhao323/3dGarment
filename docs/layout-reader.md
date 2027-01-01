# S478. Condition an instruction choice on the generated layout

[The fixed-plan audit](reflection-support.md) found that valid command vectors were available even on five of the six unfamiliar sewing orders produced by Height. Test whether local decisions become more accurate if they also use the entire predicted pattern. This test uses the original autonomous Height layouts only. No supplied panels, reference counts or mirror links from S476.

## Reader

Preserve the S461 shared-vector reader and its original bundle probabilities. Construct sets of nonempty structural options (panel masks and indexed seam bundles including their flags) in the same 10,000 training records. Rank training designs by Jaccard similarity to the current predicted set. Break ties by training rank. All absences are excluded. This retrieval consumes the decoded structure, which is itself a function of the image.

For each generated address with more than one command label, keep up to 32 nearest training designs carrying exactly this structural option. Let p be the relative frequency of a label among all training designs with this option. Let c be the count among the k neighbors. Multiply the original conditional probability by the square root of (c + 8p) / ((k + 8)p). This shrinks a neighbor frequency ratio toward one. As in S461 multiply by the estimated probability that an intact vector passes all commands in its bundle. Choose the maximum with the original label ordering for ties.

* Label changes this factor only. Amount retains the original label probabilities and uses the layout ranking for vector choices and their vote masses, via S461's same shared code pools and 32-neighbor rule. Both combines the changes.
* Permuted applies Both after randomly permuting training layout rows relative to labels and observations using NumPy default_rng seed 1478. Image probabilities and candidate sets remain unchanged.
* Retain the original Height and S461 Shared results. Report changed operation or donor, number of instruction edits, correct types and directions, complete numerical programs with and without free positions, and named recovery. Reproduce the S461 controls. Never supply a reference during prediction. Seal and check the first eight twice then all 500 twice before independent evaluation.

## Decision

Both is primary. Require at least five net additional complete sewn programs against each of Height, Shared and Permuted, no net loss of signed directions or exact numerical programs against Height, and at least one numerical success on the 42 unfamiliar graphs before expanding to drawings. Report paired gains, losses and contour intervals, the nested 111 and 42 subsets, and any type or donor recovery on the six orders. If Both fails, compare Label and Amount for the source of lost programs. No tuning on these development results. Keep E1 untouched.
