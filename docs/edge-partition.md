# S385. Train on a tighter bound for sewing assignments

[Joint backbone](boundary-energy.md) · [Earlier incident tuples](incident-training.md) · [Given connectivity](supplied-connectivity.md)

## Question and derivation

Can training for the legal assignment improve autonomous recovery on unfamiliar sewing graphs? Joint learns independent slot distributions and a boundary energy score. Its decoder already enforces coverage. Two equally good legal assignments can nevertheless be separated from illegal competitors by quite different local scores. Learn with a differentiable correction to the normalization, without ranking designs by reference geometry.

Let A have one row per panel edge used in the training vocabulary and one column per refined option. Mark a mask declaring that edge with +1, a bundle consuming it with −1, and everything else with 0. Include both ends of self seams. A legal one-hot assignment y satisfies Ay=0. For any vector u, replacing z with z + Aᵀu therefore preserves the score of every legal assignment. Since refinements of one option receive identical shifts, summing out instruction types commutes with this change.

The sum of slot log partitions F is an upper bound on the log partition over legal assignments. Starting with slot probabilities p, sum their mass for positive and negative incidences separately as a and b at each edge. Let d be the maximum number of nonzero entries in any column touching that row. Set u = log((b+ε)/(a+ε))/(2d) with ε=1e−12. This moves probability toward an undersupplied side. In a column the sum of 1/d over incident rows is at most one. By convexity of exp, using any remaining weight on zero, and log t ≤ t−1, the increase in F is bounded above by the sum over edges of

    [a (exp(d u) − 1) + b (exp(−d u) − 1)] / d.

The unregularized minimizer makes the numerator −(√a−√b)². The regularized update lies between that minimizer and zero, hence also gives a nonpositive bound. This is a finite upper bound improvement. It need not reach consistent marginals. Related ideas are [MAP reparameterization](https://cmp.felk.cvut.cz/ftp/articles/franc/Franc-MITchapter-2011.pdf) and [iterative scaling via auxiliary bounds](https://www.cs.cmu.edu/~rsalakhu/papers/boundoptdraft.pdf). Our intervention uses signed conservation of sewn panel edges in the training loss.

## Fixed comparison

Take two such simultaneous steps and differentiate through both. Evaluate Joint's local cross entropy on the adjusted logits, with the original boundary energy on the raw logits. Retain unadjusted logits at inference and the same exact-cover decoder, proposal budget and command readout. Keep the 10,000 images, stored features, vocabulary, seed, optimizer, batch order and 18 epochs. Compare to the archived Joint fit. Verify legal training labels, a self seam, ties, structural pooling, objective descent, gradients and agreement with enumeration. Replay Joint on the first 128 images for two epochs before full fitting. Check the first eight development predictions twice before all 500 and verify each archived Joint choice and score. No reference access before prediction sealing. Grade eight before the full grade. Preserve rejected plans in the denominators.

Use the S356 populations and metrics. Primary endpoint is exact panel multigraph on the 42 development cases with unfamiliar multigraph, including isolated panels and self seams. Report signed sewing order, complete contour, type and donor, all commands within 3 mm and paired contour bootstrap intervals. Show all 500, 111 unfamiliar contours and 14 unfamiliar external adjacencies. Advance to continuous drawing if the model adds three net graphs on the 42, adds a signed order there, retains at least as many external-new graphs and loses no more than five signed orders or complete programs overall, with no rejects. Otherwise keep Joint. Check if a reduction in loss on the same frozen logits actually changes where the two classifiers disagree before considering more update steps. This is a development intervention on a slot-based generator, with no change to E1.
