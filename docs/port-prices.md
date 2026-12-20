# Training the image planner with balanced sewn edge probabilities

## Motivation and comparison

The [connection count experiment](continuous-contacts-results.md) found
that joining subdivisions reconciled only five of 76 count misses. A
panel mask and an incident bundle make two predictions about the same
edge. At inference [the decoder](../scripts/decode_boundary_bundles.py)
forces one stitch endpoint at each sewn position. Training currently
normalizes all local alternatives independently.

Use the original 10,000 training images and 500 development inputs. Preserve
all Typed logits, bank sizes, supervised labels, training orders, initialization,
dropout, optimizer and schedule. Add one differentiable reparameterization
of the local scores during training. Keep the old decoder at inference.
No new parameters. Compare to the unmodified archived fits. Apply this
same training rule to shuffled operations and marginal structural labels.
A fourth control uses Typed labels with a correction shared by every
design in the minibatch. Only the first comparison uses image-specific
prices with the real supervised instructions.

## One simultaneous update

For each address j let P_j be the total local softmax probability of
panel options that mark it sewn. Let Q_j sum the probabilities of all
bundle options that attach an endpoint there. Count both ends of darts.
Let d_j be the largest number of addresses touched by any one option
touching j. Transfer λ_j = log(P_j / Q_j) / (2 d_j) from every panel
option at j to each bundle option at j. Clip the absolute price at 3
and floor the masses at 1e-20. The batch control first averages P,Q.
Add transfers over addresses, then train by the original loss on these
scores. Backpropagate through the transfer. The operation readout and
the inference scores require no such step.

For any complete feasible plan the transfers cancel exactly. Multiple
operation alternatives for a given structure have identical incidence,
so log-sum-exp pooling commutes with this update. The training effect
comes from changing the local normalization. For a score change u the
change in each log normalizer is bounded above by E[exp(u) − 1].
For a local option touching k addresses, the weights 1/d_j sum to at
most one since each d_j ≥ k. Apply Jensen to exp(u) with the remaining
weight at zero. Summing gives the upper bound

    Σ_j [P_j (exp(−d_j λ_j) − 1) + Q_j (exp(d_j λ_j) − 1)] / d_j.

Each summand is minimized at the stated unclipped price, with value
−(√P_j − √Q_j)² / d_j. Moving partway to that minimum retains a
nonpositive bound. The batch form holds on average. This fact does not
guarantee lower test errors or even better independent predictions.
The method follows the local entropy and dual decomposition ideas of
[Hazan and Urtasun](https://www.cs.toronto.edu/~urtasun/publications/hazan_urtasun_nips10.pdf).
We use a single step on sewing incidence without assuming convergence.
[SewFusion](https://arxiv.org/abs/2609.23548) separates topology from
continuous geometry. Our comparison is restricted to a discrete planner
that also selects a sewing operation.

## Checks and gate

Use seed 1212 on one CPU thread. First replay the original pilot (128
designs, two epochs) and test label incidence, cancellation, the loss
bound and the gradient. Then use all 18 epochs. Seal 16 development
predictions (1–8 and 113–120) before all 500 and grade independently.
Keep all failures. Report graph, oriented order, signed order and full
program recovery with paired changes and contour-clustered intervals.
Show the 111 unfamiliar contours and the nested 42 new multigraphs.

Advance to repeat fits and geometry only if Typed gains at least two
correct multigraphs on the 42 over both unmodified Typed and Batch,
preserves the original 500 graph and full-program totals and beats
Marginal on 500 full programs. Otherwise compare pre-decoding conflicts,
errors introduced and repaired by exact cover, and the margin to the
reference structure. Do not revise the step size using development
outcomes. This development screen leaves the 2,000 reserved designs alone.
