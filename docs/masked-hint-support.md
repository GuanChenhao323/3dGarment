# Can the first-pass hints coexist with a correct program?

[Two-pass predictions](masked-plans.md) keep the original logits on visible slots but allow the second cover to change their assignments. Before checking the predictions, define a separate diagnostic that **forces** every visible assignment on the Typed arm. This diagnoses what its own confident hints rule out under literal retention. It does not bound the soft second pass. No additional model or scoring feature is trained.

Use the [full dictionary search](typed-vocabulary-limit.md), cyclic order of sewn edges, signed stitches, and class medians. On the same pilot and 500 inputs, and the 111 and 42 subsets, count the best stage attainable under four nested settings.

1. Free uses the existing unrestricted witness.
2. Empty forces the visible empty slots only.
3. Structure adds visible panel masks and bundle edge indices and flips, leaving operation vectors open.
4. Typed also fixes the visible operation vectors.

An active hint is required to occur, even if its panel can otherwise be omitted. Any reference renaming and rotation is allowed if consistent across the program. Recompile each new witness. Count unresolved searches separately. A solution containing the whole first pass must meet or exceed the first pass at each stage. At fixed structure report losses from fixing roles separately from losses caused by fixing masks and pairings.

If Typed retains correct directed solutions for at least half of the 42 and autonomous type recovery is poor, prioritize how the model uses context over trying to rescue the representation by expanding its vocabulary. If fewer than half remain, identify which hint family made the largest reduction and do not freeze that family. This is a feasibility diagnosis using reference selection. It does not show hints are informative or available on unseen inputs.
