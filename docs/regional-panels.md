# S90. Can different panels use different regions of the same image?

The [assembly ceiling](slot-ceiling-results.md) shows that 38 of 42 unfamiliar graphs admit an exact cyclic layout using all trained local states. At the other end, [numerical corrections](gather-mixtures-results.md) alone leave most of these designs unreachable. We test a generator that learns where each panel should obtain its evidence. No target graph, panel count, region, paired design, or indication of novelty is supplied at inference. No additional image or geometry input is used.

## Hypothesis

The same visual comparison currently guides every panel. On a combination absent from training, evidence for one region could favor the wrong construction elsewhere. Train panel-specific combinations of three image regressions. To learn these combinations, hide entire families of training graphs from the internal fit and ask which visual predictions still transfer. The controls separate changing image regions, estimating panel-specific weights and withholding graph families.

## Learning

Use the original 10,000 training pairs, frozen spatial descriptors and S83 adjacency score without command labels. The global kernel averages the six cell bands and four vision quadrants as in S83. Upper and Lower average only the corresponding half of the cell bands and the two quadrants of that half. Retain the separate cell and vision weights of one half in each case. All regressions have a free intercept and ridge 0.05. All kernels use the original training-only feature standardization.

Use a deterministic sample of 4,096 training rows (NumPy default generator seed 1223, first elements of a permutation) for calibration. Group by the sorted two-depth anonymous multigraph tokens from S74. Isomorphic multigraphs always share a group. Nonisomorphic graphs with indistinguishable tokens can also share one. Assign groups in decreasing size, ties by earliest sample position, to the smallest of three folds, ties by fold number. Compare a random partition with exactly the same fold sizes, seed 1224.

Within each split each row receives only out-of-fold predictions. Each slot's categorical label is its sorted multiset of partner names, including both ends of a self stitch, or a separate absence state. Mix the three regressions with nonnegative coefficients summing to one. Minimize the summed squared error of the vector of class scores plus one times the squared distance to the global-only coefficient vector. Solve on all seven simplex faces. For one shared mixture pool the slot losses before adding the single penalty. Use no validation outcomes in the fits. Refit the three regressions on all 10,000 training rows. Save the fold allocation, scores of the fits and all mixture weights privately.

## Generation

Compare Global alone, Shared (one graph-held-out mixture for the whole garment), Random (per-slot random folds), Group (per-slot graph folds, primary), and Shift (Group with layout features 250 ranks away). All five share the full untyped local vocabulary and the same search. Requests are always read from the original query via the frozen S85 address reader after selection, including for Shift. Check the reader on every emitted plan. No S84 anchor or panel budget. The additional regressions and internal fits cost more than Global. This is a shared-decoder development comparison, separate from the formal paired test.

Mix the original S83 Plain panel scores linearly per slot. All contact demands have to agree at both endpoints. Use the same integer reparametrization, rank at most four distinct named cyclic layouts with a 20,000 node limit, and count empty or limited searches. Pilot on a small training subset before fitting all three regressions. Replay the 16 predefined predictions before completing 500. Seal all predictions and fit records before independent evaluation.

## Evaluation and decision

Use the S84 independent anonymous multigraph comparison and cyclic evaluator on all 500 designs, 111 unfamiliar contours and 42 unfamiliar multigraphs. Report hits on the first output and within four for graph, exact discrete boundary, direction and amount. Include paired gains, losses and descriptive 95% intervals over 10,000 group resamples. Compare to the frozen Old/Old and Pair/Pair as context only since those use pruned vocabularies. The 42 are a training novelty subset, not evidence of coverage beyond the source component library.

Advance Group only if it recovers at least three more first graphs on the 42 than Global, strictly beats Shared, Random and Shift there, loses at most five first boundaries and no numerical programs on the 500 versus Global, with no unresolved searches. If Group fails but the four aligned methods collectively supply at least three additional first graph hits over the best single method on the 42, examine where their predictions differ before training any selector. If even the first-four union across all correctly aligned methods covers fewer than half the 42, prioritize a different way of proposing connected panels over reranking. All union counts are reference-assisted bounds. No E1 access.
