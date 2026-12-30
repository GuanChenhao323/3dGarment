# S315. Sewn-edge ordinals during joint generation

The [address-transfer study](sewn-address-transfer.md) changed how a lookup reads a completed drawing. [Free-run placement](free-positions-results.md) moved free edges after the signed stitch order was chosen. Here we change the exact cover itself. The same image scores select panel presence, the number and locations of free and sewn edges, links and typed commands. They can select different panel combinations. Keep multi-stitch bundles intact given [the losses from independent edge generation](atomic-edges-results.md).

## Decoder

Freeze the original Height model, training set and unfiltered actions. Absolute is the S243 image decoder, replayed exactly. To build the ordinal vocabulary, read only the 10,000 training masks and link choices. For every nonempty bundle, replace the two addresses in each link by their zero-based ranks among occupied edges in the respective masks, counting from the original boundary origin. Keep operand order and flip. Record the joint rank tuple for the whole bundle under its original option, never the product of endpoint frequencies. Check every training example by expanding the ranks back into its masks.

A panel with d occupied positions now offers exactly ranks 0 through d−1. It keeps the original length for the stream budget and original mask for output. Require complete one-to-one cover of the ranks, then expand the chosen bundles into the selected masks. A self join needs two different ranks. Compile the resulting action stream and recheck every operation against its original bundle class. Ordinal references are invariant to inserting free edges that preserve the linear sewn order. This does not address cyclic changes of origin.

* Rank keeps the original pooled image score on each observed ordinal variant. It maximizes over latent variants, with no reward for having several variants. This is the primary intervention.
* Split adds log training frequency of the variant conditional on the original option. This conserves unnormalized probability mass within each source option. Both arms retain the selected source option's command logits and modal alternative.

Share the same exact-cover constraints on one choice per key, edge use, positive stitch count and action budget. No ground-truth panels, masks, degrees or link counts are given. Keep the 2,000 node limit. Report solver failures and include them in the denominator. Inspect the first eight for reproducibility before 500. Seal every variant before scoring. Replay the archived Absolute scores.

## Evaluation

Use S314 metrics and subgroups. The primary comparison is Rank versus Absolute on signed order in the 42. Compare Split with both. Count designs with changed panel selections, changed mask lengths, changed link multiplicities, moved operands, and bundles realized at an absolute address tuple outside the original per-key training vocabulary. Count hits on such designs. A new address alone is not evidence of better geometry. If the rank dictionary cannot move any operands, stop after verifying the reason.

Advance an ordinal decoder to drawing with at least ten graphs, eight signed orders and six exact contours on the 42, at least 318 signed orders overall and zero failures. If ranked addresses cost at least ten signed orders overall, identify which learned absolute relationships were lost before relaxing another link constraint. If at most one net signed order is gained on the 42 and both decoders preserve most failures, prioritize the visual evidence for selecting panel presence and boundary sizes. No change to E1.
