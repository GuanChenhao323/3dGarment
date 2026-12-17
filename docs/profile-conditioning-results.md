# How much does an unordered degree histogram identify?

Give the same frozen optimizer the [two totals](count-conditioning-results.md) and the number of panels at each degree, with no slot assignments, panel names or sewing partners. Each selected panel mask contributes one to the bin for its occupied edge count. A present panel of degree zero has its own bin. Skipped slots contribute nothing. The histogram already determines both totals because degrees sum to twice the stitch count.

| Information supplied beyond the image | Targets | Both counts | Degree multiset | Panel multigraph | Cyclic sewing order | With flips | Signed contour |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 42 | 8 | 6 | 6 | 6 | 4 | 4 |
| True totals | 42 | 42 | 17 | 17 | 14 | 11 | 6 |
| True unordered histogram | 42 | 42 | 42 | 36 | 25 | 22 | 9 |

[Original predictions](../reports/full_incidence.csv) · [Totals](../reports/count_conditioning.csv) · [Degree experiment](../reports/profile_conditioning.csv)

Of the 25 incidence misses under correct totals, 19 became hits under the supplied histogram. The remaining six still had the wrong partners or multiplicities. Of the 36 correct multigraphs, 11 failed cyclic order, another three failed the flip requirement and 13 more failed at full contour resolution. Every histogram was feasible. All 17 previous graph hits and their plans were retained. The additional information recovered only three further exact contours.

**Interpretation.** Training support for individual choices can suffice to realize a new degree combination. The histogram conveys strong structural information even though it does not specify a single pairing. This diagnostic does not establish that the image identifies those degrees, and we did not evaluate new garment geometry in either privileged arm. Only the first row is image-only generation. These 42 targets were selected by reference novelty.

**Next test.** [Predict an unordered profile](profile-prediction.md) with all 500 images retained. The original [Degree objective](mask-degrees.md) aggregates mask probabilities separately within each named panel slot. It did not establish a verification benefit. The next test asks if predicting counts without assigning the panel identities changes which combination is selected.

## Reproduction

After count_conditioning_v2, use the same paths and one CPU thread. The first four must agree on replay. The final check reconstructs all three strata from the stored solutions.

```bash
profile=(nice -n19 "$py" -B scripts/profile_conditioning.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root" "$paired" "$refs")
"${profile[@]}" --first
"${profile[@]}"
"${profile[@]}" --published
```
