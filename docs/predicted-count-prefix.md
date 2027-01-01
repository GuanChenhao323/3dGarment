# S502. Predict construction counts before choosing panel masks and seam operations

The [previous diagnostic](unfamiliar-proposals-results.md) ruled out further numerical selection on the same two drawings as a way of recovering unfamiliar programs. Earlier [count constraints](count-conditioning-results.md) supplied true totals at search time and the [latent mixture](construction-mixture-results.md) learned a global binary choice. Here we learn an image distribution over count tuples and explicitly condition the panel and instruction logits on a predicted tuple. The conditioning is soft. The legal layout can depart from the proposed counts.

Use one shared spatial network. Train on the 10,000 paired image programs and original Height targets with the same image features, 18 epoch orders, optimizer, seed, clipping and step schedule. Add one cross-entropy term for a five-integer tuple of panel count, stitch count, distinct contacts between different panels, ease count and gather count. Only training tuples define classes. The image branch cannot see any counts. During training let the layout branch see a random prefix of the true tuple, with equal probabilities for zero, three or five fields. Condition the global hidden representation by adding learned embeddings before the first normalization. Keep operation supervision in every condition.

## Blind inference

Predict four candidate tuples per image using the shared network. Keep ties in lexicographic order. Never condition on a reference at inference. Each arm gets the same four layout attempts and the original exact-cover constraints. Sum over operation refinements before selecting the structure. Recover the highest scoring operation vector for each selected connection. Record the training mode as a lookup control at exactly the same addresses. Keep repeats and failures.

* Triple uses the four highest marginal structural triples and masks both operation counts.
* Expanded uses the same four triples and supplies the most likely extension of each.
* Five takes the four highest scoring complete tuples.
* Hidden takes those same four tuples and omits both operation counts during layout generation.

No prefix is a single-attempt diagnostic. Also replay the original Height plans as a historical baseline. The primary comparison is Expanded versus Triple. Five versus Hidden isolates the additional conditioning for an allocation that permits repeated structural triples. Direct comparisons between the two allocations include different count choices.

## Independent scoring

Keep all 500 attempts per rank and the original 111 unfamiliar contours and 42 novel panel multigraphs. Report first-choice and any-of-four support separately. Reference choice among four is an upper bound. For each candidate check panel and stitch totals, the multigraph, signed sewing order, agreement on operation types, donors and all amounts within 3 mm under one signed correspondence, and exact discrete contour. Verify how often a prediction realizes the counts it was given. Decompose the primary list contrast by structural recovery and correct instructions on shared orders. Use paired intervals by target contour, 10,000 draws with seed 1212. The single frozen model controls computation within each four-way comparison. Its parameter count and training objective differ from historical Height.

Advance to coordinate generation if either conditioned arm adds at least five complete signed programs over its paired hidden-count control at rank one, or at least five among the four with at least two additional directed programs on unfamiliar contours. Require no reduction of signed order on the 111 at that endpoint. Otherwise diagnose whether alternatives were missing from the count distribution or lost by the conditional decoder. Report all outcomes as development evidence. Pilot 128 training designs for two epochs, replay training and use the final epoch only. Pilot eight for prediction and scoring and verify complete replays.
