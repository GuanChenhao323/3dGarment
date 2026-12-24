# S217. Does the neural reader need a garment-level gather count?

[S216](gather-proposal-coverage-results.md) found 111 missing counts among 178 compatible lists on the separated designs. Is count prediction also limiting the neural reader? Use the original Joint action stream, frozen Separate head, Free mapping and all 500 development images. Keep the S209 split. A gather count means a number of stitched pairs with a gather instruction, not the number of stitches or panels. Count zero is legal.

## Blind stage

Replay the archived Separate decisions exactly. For each predicted stitch j, save the three probabilities of flat and the two gather directions, and both conditional median amounts. Freeze the following alternatives before opening reference programs.

* Original chooses the largest of the three probabilities.
* Marginal chooses a gather when the two donor probabilities sum to more than the flat probability.
* Mode chooses the mode of the Poisson binomial distribution for the number of gathers using each marginal gather probability and assuming independent sites. Break ties toward fewer gathers. Pick that many sites by decreasing odds of the stronger donor against flat. This maximizes the product of the three-way probabilities at fixed count.
* Expectation uses the nearest integer to the sum of gather probabilities, rounding halves upward. Use the same ranking.

Ties in site rank favor earlier stitch indices. Use the more probable donor, favoring side zero on ties. Leave conditional median ratios unchanged. Require the ranking at the Original count to reproduce Original. Retain all masks and numbers needed to replay decisions. No fitting.

## Reference stage

Add one diagnostic using the target gather count and the frozen ranking. It can still place gathers incorrectly or flip donors. An unavailable order never passes. Score the same fixed signed addresses as S209 with no rematching. Count exact order, count, sites, donors and amounts nested on each design. Decompose count misses into too few and too many and report gains and losses against Original for sites, donors and amounts. Use all 500, separated 296, unfamiliar 111 and novel 42. Verify every original grade against S209 and record the new directed hits in the 67 separated cases whose original sites were wrong.

Use Mode as the primary autonomous arm. Require five net directed gains on the 296 with no decline in overall directed hits or in complete gather amounts on either population to consider a construction trial. Otherwise test a learned global count only if the supplied count recovers at least half of the 67 site misses with correct donors and adds at least five directed designs beyond every autonomous arm on the 296. If the supplied count fails this check, concentrate on distinguishing sites on the generated panels. This test cannot establish a solver benefit.
