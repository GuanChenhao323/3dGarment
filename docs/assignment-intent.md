# Can the same topology require different instructions?

The [assignment diagnostic](joint-assignment.md) recovered 14,264 of 14,266 partners given the reference edge classes. We ask how much of the sewing program can be recovered from this information alone. This is a privileged diagnostic on labelled topology. No method in this section generates contours or changes geometry.

## A training lookup without images

We group the 10,000 training designs in two ways. A class key retains panel order, boundary origins, free edges, openings, closures and separators. A full key additionally specifies every closure address, orientation flip and endpoint order bit. At each opening we canonicalize the relation direction relative to the opening edge. If the stitch record lists the other endpoint first we swap the relation side. This operation preserves the physical meaning of the donor. We separately compare the assigned partners and flips with the endpoint order bit removed.

| Training key | Distinct keys | Repeated keys | Designs in repeated keys | Keys with different assignments | Different roles | Different gather ratios |
|---|---:|---:|---:|---:|---:|---:|
| Classes | 3,926 | 1,063 | 7,137 | 173 | 759 | 760 |
| Full | 4,154 | 1,058 | 6,904 | 0 | 724 | 739 |

The last three columns count overlapping groups. A role specifies equality, ease or gather and the side where applicable. Different ratios means that at least one opening has the same gather role on multiple examples with different ratios rounded to five decimals. The [training table](../reports/assignment_intent_train.csv) counts 4,814 designs in full keys with varying roles and 4,697 in full keys with varying ratios. These counts measure exposure to variation. They do not imply that all such designs will incur a metric violation.

For a development query, we take the most frequent training action sequence with its key. At each opening we independently vote on role. Ties use the smallest code or lexicographically first action sequence. We take the median training log ratio among instances with the chosen gather role. This is an empirical lookup with no adjustment to the donor length. We evaluate requested receiver length using the true donor length and require an error at most 3 mm. Missing lookups score zero in the overall counts.

| Among 500 development designs | Classes | Full |
|---|---:|---:|
| Designs with a training entry | 380 | 365 |
| Exact graphs recovered | 352 | 365 |
| Seams with a training entry | 9,257 | 8,704 |
| Correct partner and flip | 9,210 | 8,704 |
| Correct partner, flip and role | 8,124 | 7,671 |
| Nonmodal gathers with a training entry | 1,380 | 1,337 |
| Correct nonmodal role | 846 | 830 |
| Correct nonmodal role and amount | 83 | 82 |
| Correct nonmodal partner, flip, role and amount | 82 | 82 |

The full set contains 14,266 seams, including 2,463 gathers outside the training mode of 1.10 and 129 at the mode. Both keys achieved all four criteria for 114 modal gathers, with no entry for the other 15. Among 62 new sewing orders, nine reference class sequences had a training entry, and none of the retrieved graphs matched. See [the split counts](../reports/assignment_intent_500.csv). On the full key, graph recovery for a supported query is automatic because the query already gives the answer. The purpose of that row is to hold connectivity fixed while testing instruction ambiguity.

## A lower bound in millimetres

Numerically different ratios can still agree within the allowed tolerance. We therefore give a hypothetical lookup access to all ratios in the evaluated split and allow it to choose the best constant ratio separately for each opening of each full action sequence and donor side. In the stricter grouping, the entire sequence of rule types and sides must also match. This grants information that a generator would have to infer.

For true donor length D in millimetres and declared gather ratio r, an inverse ratio u passes the requested receiver-length test exactly when

$$
u \in [1/r - 3/D,\;1/r + 3/D].
$$

For a group of n observations, let c be the largest number of these closed intervals covering one point. Any deterministic amount prediction based only on the group key misses at least n − c observations. We compute c by sweeping the sorted endpoints with starts before ends on ties. Each private witness file retains two disjoint intervals for every conflicting group in the sensitivity analysis. We compute the bound separately on training and development records. A group is repeated if it includes at least two designs after filtering.

| Split and key | Filter | Gathers | In repeated groups | Conflicting groups / repeated groups | Minimum misses |
|---|---|---:|---:|---:|---:|
| Training, topology | All | 55,096 | 25,600 | 4,931 / 6,022 | 12,953 |
| Training, topology and roles | All | 55,096 | 17,865 | 3,434 / 4,375 | 8,486 |
| Training, topology and roles | Consistent | 49,974 | 16,338 | 3,116 / 4,009 | 7,670 |
| Development, topology | All | 2,592 | 343 | 98 / 121 | 121 |
| Development, topology and roles | All | 2,592 | 228 | 62 / 81 | 76 |
| Development, topology and roles | Consistent | 2,379 | 220 | 58 / 77 | 72 |

In the consistent subset the actual cut receiver length also agrees with the declared request within 3 mm. Of the 220 repeated development gathers in this subset, at least 72 (32.7%) must miss under any one prediction per key. Relative to all 2,379 consistent development gathers the same bound is 3.0%. The [complete table](../reports/topology_ratio_bound.csv) includes singletons in the overall denominators. This is an empirical bound on information in discrete actions and roles. It does not apply to a method that also reads continuous geometry, images, measurements or other design information. It does not imply that the original cut pieces cannot be sewn.

## Is there image evidence for the amount within a program?

We [replayed archived receiver predictions](receiver.md) with the true action stream and queried the annotated donor direction. The model predicts both directions before we select one for evaluation. We grouped the development designs by their entire serialized action sequence and ordered list of roles, withholding the numeric amounts. This produced 21 repeated groups with gathers, involving 65 designs and 228 gather observations. Several gathers can share an image. The 81 repeated opening keys above are individual seam positions within those 21 design groups.

A permutation exchanges entire prediction vectors within one design group, keeping all seams of a design together. At fixed action sequence, this changes which image produced the predictions. Every target retains its own donor length, annotated direction and reference ratio. We computed the exact expectation over all within-group permutations by averaging each target against every possible source in its group. The randomization distribution uses 10,000 permutations with seed 1212. The two-sided Monte Carlo p-value compares absolute deviations from the permutation expectation, adding one to numerator and denominator. This exploratory test assumes that predictions are exchangeable within these groups under the null. It does not separate garment appearance from other correlated image cues.

| Head | Aligned hits / 228 | Expected hits after exchange | Aligned error (mm) | Expected error (mm) |
|---|---:|---:|---:|---:|
| Independent | 90 | 78.364 | 16.671 | 25.119 |
| Shared | 90 | 78.764 | 16.632 | 25.105 |
| Original program | 85 | 75.088 | 17.210 | 24.451 |

The [independent head](../reports/same_program_exchange_500.csv) gained 11.636 hits relative to the exchange expectation (p = 0.0091) and reduced mean absolute request error by 8.448 mm (p = 0.0002). Restricting the targets to the 220 consistent repeated observations gave 90 hits against 78.364 and mean error 16.345 versus 25.102 mm. The source images for that sensitivity analysis still come from the complete design groups. This check uses the true side. It does not require successful role prediction, generated topology or successful projection.

### Sensitivity to individual groups and the training mode

A [post hoc split](../reports/same_program_groups_500.csv) shows that nonmodal amounts account for most of the gain. Among 164 nonmodal gathers in 15 groups, the independent head achieved 30 hits against an expectation of 19.5 (p = 0.0230) and mean error of 22.853 versus 34.584 mm (p = 0.0002). Among 64 modal gathers in nine groups, the counts were 60 and 58.864. A group may contain both kinds. Excluding one contributing group at a time left the nonmodal absolute error reduction between 8.088 and 13.266 mm. The range describes sensitivity to exclusion of a single group.

Aligned image evidence helps distinguish some amounts even among designs with identical topology and role labels. The independent head still missed 134 of 164 nonmodal requests. An association within these groups does not establish that images uniquely determine the program. The constant oracle sees all target ratios and can overfit each small group, so we do not use it as a deployable baseline.

## Reproduction

Use `args`, `PAIR` and `py` from the [transfer experiment](reachable-vertex.md), `D` from the [panel study](panel-counts.md#reproduction) and `Rcv` from the [receiver experiment](receiver.md#reproduction). The image test reuses that experiment's aligned predictions. All files stay under the private home directory.

```bash
set -e
L="$Q/assignment_intent"
for part in small full; do
  flags=()
  if [[ "$part" == small ]]; then flags=(--small); fi
  "${py[@]}" scripts/audit_assignment_intent.py "${args[1]}" "$PAIR" "$D/order" "$L/lookup/$part" "${flags[@]}"
  "${py[@]}" scripts/bound_topology_ratio.py "$PAIR" "$L/bounds/$part" "${flags[@]}"
done
"${py[@]}" scripts/permute_same_program.py "$PAIR" "$Rcv/probe" "$L/bounds/full" "$L/exchange"
"${py[@]}" scripts/audit_same_program_groups.py "$PAIR" "$Rcv/probe" "$L/exchange" "$L/groups"
```

The [paired training experiment](gather-contrast.md) tests whether supervising these differences improves generated patterns.
