# Which parts of a program change the peer contrast?

This is an exploratory follow-up to the [whole-program exchange](paired-program-peers.md). The original programs recovered 67 complete instruction sets and verified 76 designs. Replacing each with a uniformly chosen compatible peer where available gave 66.17 and 73.03 in expectation. In 185 unordered pairs of complete designs with incompatible reference requests, none recovered both full sets. We retain all development predictions and the original solver. No classifier is fit on these cases.

## Decomposition

Start with the peer program and restore the recipient's own fields using three switches.

1. **Type** replaces the entire instruction when types differ. The associated side and value must travel with a new type. This is a type substitution with its parameters, not an isolated categorical parameter.
2. **Side** restores the original donor only on shared directed types. The peer's value stays in place unless Amount is active.
3. **Amount** restores the original value on shared directed types. The side stays in place unless Side is active.

Execute all eight combinations. Keep the complete input geometry, recipient references, displacement allowance and independent checker unchanged. Verify exact endpoints against the existing exchange archive and reuse identical operation lists on the same drawing. Seal new solves before grading. Pilot on ranks 1–8 and reproduce on 1–500. Retain singletons and rejections. Average uniformly over other designs within each key before summing over recipients, retaining multiplicity. Attribute the difference between Emitted and Peer by averaging marginal changes over all six orders of the switches. Check exact additivity before rounding. Report full instruction recovery, verified, joint, T2, matched instruction hits, self-pass, cuts and fidelity. A negative value is a loss when restoring that field.

## Can one fixed emitted program per key match these outcomes?

For each repeated key, tabulate the best and worst sums obtained by choosing one member's emitted program for everyone in that key, including itself. Also count keys where a single choice covers every existing success and keys where changing programs between designs outperforms every such fixed choice. Compute each endpoint separately. This uses the evaluation outcomes as an oracle to test finite-sample representability. It is an upper bound only for selecting one observed program per key. It cannot be used for autonomous generation. Check whether any of the 185 incompatible pairs simultaneously recover all types, all sides and all amounts, to distinguish a numerical bottleneck from missing type information.

Use these results to identify which fields merit improvement. Do not change the reserved comparison. An expected change of less than one whole design, or one concentrated in a single key, cannot support a general claim about learned personalization.
