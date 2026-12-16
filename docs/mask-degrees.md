# Marginal supervision for optional panel degrees

[On development images](conditional-link-results.md), no change to pairing alone could repair any of 182 wrong Conditional multigraphs at fixed occupied positions. We now intervene at training time. A single photograph can be compatible with multiple hidden boundaries. The selected number of sewn positions may be useful even when we cannot resolve the full mask. This test cannot distinguish such ambiguity from other prediction errors.

Each optional named panel p has a distribution over masks including an absent state. Group masks by the number of occupied edges. Absence has its own class, distinct from present with zero occupied edges. Given panel logits z and target mask m, add

    logsumexp(z) − logsumexp(z[j] for j with degree(j) = degree(m)).

This is the negative log marginal probability of the target degree. It adds no parameters and makes no inference-time use of reference counts. A seam on the same piece consumes two edges. This differs from predicting auxiliary labels from the state of a serial decoder. Here the marginal is a function of the same logits used in exact cover.

## Fixed development comparison

Keep the original 277 categorical losses summed per image. Replay the unmodified Joint training and verify exact tensors and loss history against the archive. Compare it with two additional fits from the same initialization.

* Weight adds one more copy of each panel mask loss.
* Degree adds the marginal loss above once per panel.

Use all 10,000 training images, seed 1212, the original 18 epoch orders, optimizer, clipping, learning rates and final checkpoint. Test the pipeline on 128 training rows and two epochs first. All three use the original Joint decoder without conditional reweighting. Seal predictions for all 500 development images before scoring. Require the paired 16-image pilot to replay. Reuse the original Joint plans only after fit replication. Exclude reserved data.

The primary comparison is Degree versus Weight on correct anonymous panel multigraphs. Report both against Joint. Include every failure. Also compare panel and stitch counts, degree multisets, oriented orders and signed contours. Report gains and losses with paired 95% bootstrap intervals. Repeat on the predefined development subsets. Advance Degree to drawing only if its multigraph total exceeds **both** comparators, unseen oriented agreement is at least Joint's, and overall exact agreement is at least Joint's. Otherwise retain the existing drawing plans. This gate guides development and does not establish statistical significance.
