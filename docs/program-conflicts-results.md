# S488–489. Whole-design ambiguity after fixing the discrete sewing program

[S488 protocol](program-conflicts.md) · [Interval search](../experiments/structure/program_conflicts.py) · [Bounds](../reports/program_conflicts_bounds.csv) · [Image exchange](../reports/program_conflicts_exchange.csv)

[S489 protocol](program-peer-audit.md) · [Graph check](../experiments/structure/program_peer_audit.py) · [Optima](../reports/program_peer_bounds.csv) · [Peer availability](../reports/program_peer_support.csv)

## What is given

Use the 10,000 training designs with 301,662 stitches. Grant the true edge counts, boundary origins, indexed partners, flags, endpoint order, types, supply sides and the distinction between fixed and variable gathers. The ranked key gives each panel its stored rank. The named key retains its actual identifier as well. Sort stitches by the ordered operands. Each numerical coordinate has a fixed address. No correspondence changes are permitted. All targets in a group share one predicted vector, which can be chosen with full knowledge of the training answers. Neither the inventory of observed codes' numerical values nor a discretization limits the choice.

For a reference request r at a receiving length L, a candidate s passes when |s − r| L ≤ 3(r + b), with b = 0 for a gather and b = 1 for an ease limit. An equality has no numerical coordinate. This is the numerical instruction check on the target receiver. It differs from the [inverse-ratio test on individual gathers](assignment-intent.md#a-lower-bound-in-millimetres) and from the geometric check after projection.

## Why the ceiling is exact on these records

Each design contributes a product of closed intervals. For any set with a common point, moving one coordinate to the largest lower endpoint in that set preserves feasibility. Branching on the subsets at these endpoints therefore includes an optimum. We prune by maximum overlap on a single coordinate and check small groups independently by enumeration. The implementation skips any branch already contained in a previously explored branch. We saved one maximizing vector and the designs it satisfies per group.

The second implementation rebuilt the keys and receiver lengths from the original records. It joined two designs whenever the difference on each axis was no larger than the sum of the two corresponding tolerance radii. Each clique has a common point because the greatest lower endpoint is at most the least upper endpoint on every axis. We computed the maximum clique size independently with NetworkX 3.4.2. Both procedures agreed on every group, including the 211-design largest group. We also checked the saved numerical witnesses by substitution.

| Discrete program | Groups | Repeated designs | Designs in conflicting groups | Minimum misses from hardest single axis per group | Minimum whole-design misses | Maximum passes |
|---|---:|---:|---:|---:|---:|---:|
| Panel ranks | 5,548 | 5,403 | 2,894 | 1,769 | 1,821 | 8,179 |
| Panel names | 5,687 | 5,270 | 2,758 | 1,642 | 1,687 | 8,313 |

Even with names the minimum loss is 16.87% of these training designs. Combining coordinates adds 45 unavoidable losses over the strongest single-coordinate bound in each group. This finite-sample result applies to one deterministic amount vector per given key at the recorded addresses. It does not limit a model with continuous geometry, image evidence, other measurements, or a different matching rule.

## What another example can supply

For each named design with a peer, transfer the entire vector from the nearest other image in the group under standardized regional descriptors and cosine similarity. Compare with the exact mean over uniform peer choices. For uncertainty, permute assignments of images to whole programs within groups 10,000 times, preserving the image-neighbor graph. This is a training diagnostic under conditional exchangeability.

| Named subset | Designs | Visual hits | Uniform expectation | 95% permutation range | Two-sided p |
|---|---:|---:|---:|---:|---:|
| Repeated | 5,270 | 2,689 | 2,677.49 | 2,650–2,705 | 0.414 |
| Conflicting | 2,758 | 259 | 244.77 | 218–271 | 0.301 |

In conflicting groups, 1,963 designs had no passing peer and none accepted every peer. Only 795 could benefit from choosing the right image. Among those, the image neighbor passed 259 (32.58%) compared with 244.77 expected (30.79%). Allowing the answer to choose a separate peer per panel pair covered 906. Further splitting the selection per command added zero. There were 2,182 designs with at least two peers in conflicting groups, and 906 is also the attainable count on that subset. We therefore [tested interpolation](program-interpolation.md) before any further neighbor training. These results describe peers with exactly the same discrete program. S484 used a much broader inventory across different designs and locations.

## Reproduction

Use the training and feature variables from [S485](incident-shortlist-results.md#reproduction). These single-thread stages run 128 training cases and replay, then all 10,000 and replay. Keep the group records under the private study root.

```bash
run_stage experiments.structure.program_conflicts "$ROOT" "$PAIRED" "$FT" "$TOWER" "$CELLS"
run_stage experiments.structure.program_peer_audit "$ROOT" "$PAIRED"
python -B -m pytest -q -p no:cacheprovider tests/test_program_conflicts*.py tests/test_program_peer_audit*.py
```

S488 registration ec9a3dc4, implementation 5b7fb38b, aggregates eb643a54, decimal field test correction c3fef8c5. Full receipt `001adc7d59d17a61b1d23dea21131ccfe0b491acf2abf00bc4ca96266bf712c7`.

S489 registration eb643a54, implementation 9ddfa2de, aggregates 121e28b3. Full receipt `55c7aae9c34ab3b302d3913f23743983833320c52089d68d2601bf96b6d8f79d`.
