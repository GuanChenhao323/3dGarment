# S101. Why two sets of 76 verified designs differ

[Four-way protocol](verification-paths.md) · [First failure](discordant-contacts.md) · [Assignment witness](discordant-assignment.md) · [All paths](../reports/verification_paths.csv) · [Overlaps](../reports/verification_union.csv) · [Discordant designs](../reports/verification_discord.csv) · [First failures](../reports/discordant_contacts.csv) · [Assignment costs](../reports/discordant_assignment.csv)

Out of 500 development images, 61 designs verified under both Geometry with Procedure (G) and Program with Emitted (E). Each verified 15 others. For those 30 differences the largest category was an incomplete initial geometric match on the losing drawing. Only six could be recovered simply by swapping its instruction source. The [original results](paired8-results.md) and the reserved protocol remain unchanged.

## Each image has four outcomes

The reference checks use the original direct numbers and solver. C uses a second adapter pass to continue the Geometry drawing. P uses the same training lookup as G on the Program drawing. Each path in the CSV lists G, C, P, E after the prefix v. Verification requires complete correspondence. The verification count does not require matching the numerical instruction list. Strict and T2 retain their original definitions.

| Test | G | C | P | E | G or P | C or E | G or C | P or E | G or E | Any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Verified | 76 | 78 | 73 | 76 | 87 | 89 | 81 | 78 | 91 | 92 |
| Strict | 81 | 81 | 76 | 78 | 91 | 92 | 85 | 80 | 94 | 95 |
| T2 | 109 | 114 | 104 | 108 | 123 | 129 | 118 | 111 | 128 | 132 |

The unions require reference answers. Both learned readers gained five verifications over the lookup on their respective drawings. Three gains occurred on the same images. Both losses of E against P also occurred among the three losses of C against G. Among the 111 unfamiliar contours none of the four pipelines achieved Strict or Verified, and the union of T2 passes contained just three designs.

## The 30 discordant cases

| Winner | Losing initial correspondence incomplete | Other reader recovers loser | Both readers fail despite complete match | Winner retains IoU and F1 |
|---|---:|---:|---:|---:|
| G | 10 | 2 | 3 | 9 |
| E | 7 | 4 | 4 | 10 |

The last column overlaps the others. Two of the seven complete drawings that failed under both readers verified raw or under equality projection. The other five failed under all four tested policies on that drawing. Changing the reader adds five potential verifications beyond the 87 available by choosing between drawings with lookup. That exceeds the stopping threshold of two. The 17 incomplete matches meet the criterion to prioritize preserving correspondence.

## Do missing matches imply missing structure?

The incomplete losing drawings comprise seven Geometry and ten Program outputs. Their [original first failures](../scripts/audit_edge_capacity.py) separate one edge shortage, one panel assignment, seven edge assignments, two stitch count changes and six changes in which edges are sewn. None failed solely on partners once the same edges were selected. None lacked panels under the capacity check. These counts are conditional on the other endpoint verifying. Across all 500, panel shortages alone affect 95 Geometry and 104 Program outputs.

We additionally checked all 41 images where just one generator had a complete initial match. The 17 above form a subset. The [geometric assignment test](edge-assignment-results.md) checks panel and edge correspondence jointly with seam incidence. It can admit a reference-dependent assignment when the matcher preferred another. It does not replace the official matcher.

| Incomplete drawing | Rejected | Different panel or seam count | Different incidence at equal counts | Higher panel cost | Higher edge cost at tied panel cost | Tied |
|---|---:|---:|---:|---:|---:|---:|
| Geometry, all 13 | 1 | 2 | 1 | 4 | 5 | 0 |
| Program, all 28 | 3 | 7 | 2 | 7 | 8 | 1 |
| Geometry, E wins on 7 | 0 | 1 | 0 | 2 | 4 | 0 |
| Program, G wins on 10 | 0 | 4 | 0 | 0 | 5 | 1 |

No enumeration reached its limit. Among the 17, five disagree on panel or seam counts. All remaining 12 already have the intended cyclic order and orientation of sewn edges after removing free edges. Only one also has the exact signed boundary including free edges. Of these 12, one has a tied assignment, nine require a costlier edge assignment at the original panel optimum, and two require a costlier panel assignment. Only two have both extra costs within 2 mm. These are sums of distances, unrelated to a maximum allowed vertex motion. A count difference alone cannot establish that a required panel is absent.

This evidence gives little reason to change tie handling. The next distinction is between a different placement of free boundaries and a geometric discrepancy at the sewn edges. A correspondence check that keeps the ordered sewn edges fixed can distinguish them. A target-dependent match remains diagnostic.

## Reproduction

Use the [paired fidelity setup](paired-fidelity-results.md#reproduction), with Large pointing to the 8B study and its own paired manifest. The smaller planner has a different manifest even when the validation geometry file matches. The first two analyses replay eight cases and then 500, the last replays the first eight qualifying cases and then all 41. Omit `--published` for fresh records. Raw outputs, identities, mappings and per-image checks remain private.

```bash
s=experiments/structure
args=("$star" "$Continuation")
taskset -c 27 "$py" -B "$s/verification_paths.py" "${args[@]}" --published
taskset -c 27 "$py" -B "$s/discordant_contacts.py" "${args[@]}" --published
taskset -c 27 "$py" -B "$s/discordant_assignment.py" "${args[@]}" "$Large/paired" "$Refs" "$Validation" --published
```
