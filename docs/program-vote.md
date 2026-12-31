# S425 · Voting on entire instruction programs on a single generated draft

## Question

A single Geometry adapter generates free panels and stitch partners. Can a training-only reader choose a coherent program on these addresses more reliably than voting separately at each stitch? This is a one-image-decode method, with additional CPU work and training storage. It does not change a generated partner, retrain Geometry or give evidence for novel graph generalization. It tests instruction prediction under a fixed initial coverage ceiling, following the [two-pass study](parallel-commands-results.md).

## Frozen inference

Use the same 10,000 training patterns, 500 development prompts, frozen Geometry responses and Procedure fallback. Hash each complete named list of panel sizes in edges and unordered stitch pairs with flips using the existing whole-program exchange key. Within a key, sort stitches and both endpoints lexicographically. Retain training lengths and declared command codes with the donor expressed relative to the sorted pair. No coordinates or images are retrieved. Use at most 32 nearest training designs in root mean square log arc length distance over all stitched endpoints (floor lengths at 1 mm). Break ties by training row. Reject no additional drawings. Fall back to Procedure when the exact graph is absent or no stitch exists.

A candidate is supported on a training stitch if type and directed donor match and its request differs by at most 3 mm under the independent grader's receiver convention. Compute the full candidate by training design by stitch agreement array among the selected neighbors. The three policies have the same neighbors and labels.

* Marginal takes each stitch independently from the candidate with most supporting designs at that stitch.
* Sum selects one entire training vector maximizing the total number of supported stitches.
* Whole selects one entire vector maximizing the number of designs on which every request is supported, then total supported stitches.

All remaining ties favor the nearest candidate. Return operations rebound to the generated operands. Reuse equal operation streams and use the unchanged 10 mm solver on new ones. This reader is restricted to existing whole programs in Sum and Whole. Marginal can recombine them. The scoring map is never an input. The conditional reader only sees Geometry and the training bank. Verify disjoint training and development design IDs.

## Decisions before outcomes

The primary comparison is Whole against Marginal on Joint across all 500. Sum isolates the benefit of changing the objective at fixed action space. Report differences against Geometry Procedure and single-pass Program with its own drawings. Retain all failures. Measure independent full-rule recovery before solving, correct commands, T2, strict, Verified, Joint, IoU, stitch F1 and changed commands. Report unsupported, single-candidate and multi-candidate strata. Pair by design and use the original 325 target contour groups for descriptive intervals. Include support and sign sensitivity for sparse Joint changes. Audit the first 128 training items before the full bank, then eight evaluation cases before all 500. Seal predictions before opening references.

Prefer Whole for further work only if it improves Joint over Marginal and Procedure, does not lower Verified or T2 relative to Procedure, and improves full-rule recovery over Sum. If Sum and Whole pick virtually identical programs, examine whether the neighbor labels contain conflicting alternatives. If all variants mostly fall back or offer no gain over lookup, avoid tuning the neighbor count on these 500 designs. This is an exploratory reader comparison and cannot replace the 2,000-input primary test.
