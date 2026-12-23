# S87. What does the receiver length tell us?

[S86](partial-vote-results.md) found 138 correct directed programs but only 75 numerically correct programs on the original first layouts. Before training a new geometric predictor, ask whether supplying an actual receiving length can help recover the remaining requests. This **privileged diagnostic** cannot improve a generator score. No reserved test is read.

## Rationale

The [GarmentCode implementation](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py#L1055-L1075) computes projected interface lengths using ruffle coefficients. The length on one side alone does not algebraically specify the coefficient. [InverseDraping](https://arxiv.org/html/2604.02764v1) separates intermediate geometry from pattern inference. [DressAgent](https://arxiv.org/html/2610.15582v1) uses feedback from simulated proposals. Neither establishes whether a receiver estimate suffices for the independently declared requests in our benchmark. We isolate this narrower question before adding a geometric stage.

## Fixed comparison

Use both S86 Original lists with their original partners and roles. On a direction hit find one deterministic cyclic assignment using only boundary structure, kind and side. Mask both length and amount before matching. If no such assignment exists every policy fails. Otherwise reveal the true receiver length for each numerical address on this assignment. Do not reveal donor length or amount to the numerical policies. Grade resulting programs by the independent cyclic checker over all valid assignments. Count all 500 in each arm, including the 111 unfamiliar contours and 42 unfamiliar graphs.

At each generated address and directed role retain the S85 training actions plus the median. A training observation accepts a prediction by the original 3 mm rule on its own receiver. Choose the action satisfying the most observations, preferring the median, then the closest to it, then the smaller value. Compare the original median, the full training frequency vote, the 64 closest training observations by absolute difference from the true receiving length, and a negative control using the same lookup after cyclically moving training lengths by half the stratum size in training order. The control changes only the lookup coordinate. Preserve each original length when grading a training vote. Break distance ties by training order. The numerical reader receives no image, except through the original plan and roles.

In separate diagnostic arms replace only gather requests or only ease caps by their exact declarations under the frozen correspondence. Also replace both as a positive check. These interventions may use values outside the training catalog. They quantify where supervision matters. They are never candidates for a predictor.

## Decision

Seal 16 cases then all 500. Report paired changes and descriptive 95% intervals from 10,000 reference-group draws. Pursue predicted receiving lengths for this reader only if the privileged length vote gains at least five complete programs over the original on Old/Old, beats both frequency and rotated lookup, and beats or ties the original on Pair/Pair. Otherwise end this route. Use the two single-kind interventions to prioritize the operation with greater isolated recovery if the difference is at least five on Old/Old and has the same sign on Pair/Pair. A tie or a reversal gives no priority. This test cannot prove non-identifiability or bound all geometric models.
