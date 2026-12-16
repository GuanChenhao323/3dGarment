# What does the stored gather ratio add to an edit?

The same projected parent, selected gather address, donor, 5% increase, geometry solver and new 10 mm movement limit were used in all comparisons. The solver received no independent labels. We replayed the [original audit](message-edits.md), including the original and final matching, on all 388 development images. Of 276 selected edits, 134 had a stable counterpart of the intended type and direction before editing. None of the 276 solves failed for any policy.

## Primary result

Stored hit 51 of the 134 stable targets. Reading the ratio from the current curves hit 48. Stored gained four and lost one, a difference of +2.24 percentage points with a paired 95% interval from −0.75 to +5.22. Across all 388 prompts, counting ineligible cases as misses, the difference was +0.77 points (−0.26 to +2.06). Stored also had one fewer complete geometric success. The [prespecified criterion](edit-readback.md) for a benefit of retaining the scalar failed. The interval permits small gains or losses.

| Policy | Target hits / 134 | Hits requiring movement / 46 | Complete geometry / 134 | Other stitches harmed | Cut failures / 134 |
|---|---:|---:|---:|---:|---:|
| Repeat original instructions | 13 | 0 | 0 | 18 | 21 |
| Stored amount and remaining instructions | 51 | 41 | 13 | 18 | 21 |
| Read amount, keep remaining instructions | 48 | 42 | 14 | 18 | 21 |
| Visible length rule for remaining instructions | 52 | 46 | 5 | 189 | 23 |
| Default 1.10 before the edit | 46 | 32 | 13 | 15 | 22 |

A hit requires the same target after rematching and agreement with the independently increased ratio to 3 mm. The complete geometry diagnostic also requires all directed relations to pass, stable complete correspondence and no cut defect. It omits T2. Harm counts other previously passing stitches that now fail at their original reference addresses. Multiple stitches can be harmed in one design. Cut failures across all 276 selected designs were 64, 64, 64, 67 and 65 respectively.

## When does the saved value change the outcome?

The [exploratory breakdown](../reports/edit_readback_parents.csv) separates satisfaction of the original reference on the parent from accuracy of the predicted amount measured on the reference receiver. These are distinct properties.

| Parent passes | Stored amount accurate | Designs | Stored hits | Read hits | Stored only | Read only |
|---|---|---:|---:|---:|---:|---:|
| Yes | Yes | 48 | 45 | 45 | 0 | 0 |
| Yes | No | 2 | 0 | 1 | 0 | 1 |
| No | Yes | 10 | 6 | 2 | 4 | 0 |
| No | No | 74 | 0 | 0 | 0 | 0 |

All four gains occur in ten cases where the original geometry failed despite a good predicted amount. None of the six Stored hits in this group satisfied the full geometry check. The one loss occurred with an inaccurate amount and an initially passing parent. A policy choosing between the two methods by this table would leak the reference program.

The 24 stable targets on 76 previously unseen contour structures yielded six Stored hits and five Read hits. The corresponding counts among 11 stable targets on 34 novel multigraphs were three and two. Neither method achieved complete geometry on either subset.

## Why inspect the rest of the program?

Read and Visible use the same numerical target. Visible gains four target hits without losing any, but drops from 14 to five complete geometry successes. In the 26 preselected cases with complete stable correspondence, an accurate amount and a newly failing target, both hit all targets. Only Visible harms other previously passing stitches in these cases, with 43 losses. Its length rule rounds ratios and infers ease from small differences. This comparison alone cannot show whether the remaining program helps against simpler approaches that preserve existing proportions or edit only the selected pair.

[Counts](../reports/edit_readback_counts.csv) · [scores](../reports/edit_readback_scores.csv) · [paired changes](../reports/edit_readback_pairs.csv) · [reproduction](../paper/reproduction.md#editing-from-measured-arc-lengths)
