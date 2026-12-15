# Does a learned relation head transfer to free 8B drawings?

## Frozen decision test

Keep both [8B generators](paired8-results.md) frozen. Evaluate ranks 113–500 of the same development split. Parse the generated panel names, cyclic edge addresses and stitch pairs. The auxiliary model reads a projected feature of the corresponding image and the proposed structure. It receives neither reference slots nor target pairings. It does not use the generated coordinates to infer lengths. Preserve every generated operand and direction, including self-seams. A name outside the 75 learned slots or a structure outside the stream limits causes abstention, scored as zero recovered instructions. Count generation rejections separately. This dependence on predicted names limits transfer to arbitrary design systems.

Read the instructions from the [frozen message heads](edge-messages.md) trained under matched conditions on 10,000 patterns. Measured uses length-derived labels, Program uses procedural declarations. Discard both heads' geometry outputs. Replace the Program image with that of the next development case, wrapping at 500, as a control for the value of image features at fixed addresses. Compare with the frozen procedural address lookup and with the original emitted instructions on Program drawings.

The primary comparison is full instruction recovery by Program versus Measured on the same Geometry adapter outputs. A success requires complete correspondence and all independently matched instructions correct under the existing 3 mm test. All 388 images count. Report correct matched seams and changes on Program drawings as secondary outcomes. If the procedural reader beats both Measured and the strong lookup in full recoveries on Geometry, run the independent execution and fidelity comparison. Otherwise localize failures before spending more compute on projection. This is a two-model development experiment. No extra generator is allowed into E1.

## The advantage changes when amounts count

| 8B source | Reader | All roles and sides | All instructions | Correct matched seams | Correct gathers at ratios other than 1.1 |
|---|---|---:|---:|---:|---:|
| Geometry | Measured | 58 | 27 | 4,716 | 85 |
| Geometry | Program | 81 | 47 | 5,034 | 74 |
| Geometry | Program, shifted image | 66 | 38 | 4,784 | 22 |
| Geometry | Procedure lookup | 71 | 51 | 5,115 | 29 |
| Program | Measured | 51 | 24 | 4,646 | 74 |
| Program | Program | 73 | 48 | 4,949 | 63 |
| Program | Program, shifted image | 61 | 37 | 4,721 | 15 |
| Program | Procedure lookup | 63 | 48 | 5,009 | 25 |
| Program | Original emission | 72 | 51 | 4,964 | 33 |

Each row keeps 388 designs. Geometry and Program rejected 19 and 26 generations. Another 10 and seven respectively contained unknown panel names. The frozen heads abstained on these. All 103 and 94 fully matched drawings were supported. The supported-only seam totals reverse the comparison with lookup on both generators (5,034 versus 4,950 and 4,949 versus 4,878). That comparison excludes 209 and 177 matched seams, respectively.

On Geometry, training on declarations gained 22 full recoveries and lost two versus measured supervision (+5.15 percentage points, 95% paired bootstrap interval +2.84 to +7.73). Versus lookup the network gained 13 and lost three when checking roles and sides, but gained two and lost six after checking amounts. Only 47 of its 81 role-complete cases passed the amount criterion versus 51 of 71 for lookup. These populations overlap and have different membership. Shifting the image reduced full successes by nine. Information from the image matters even given the proposed topology. The execution gate against both controls did not pass. This study measures labels before solving.

[Counts with the common denominator and coverage split](../reports/draft_edges_scores.csv) · [Paired design differences](../reports/draft_edges_pairs.csv)

## Reproduction

Use the same four roots as in [graph search](bundle-graph-search.md), then the validation and canonical address archives in [the 8B study](paired8-results.md).

```bash
for part in --first ""; do
    python scripts/read_draft_edges.py "${roots[@]}" "$paired" "$root" "$validation" "$head" ${part:+"$part"}
done
for part in --first ""; do
    python scripts/grade_draft_edges.py "$validation" "$generated" "$lookup" "$refs" "$head" ${part:+"$part"}
done
```

## A fixed amount substitution before scoring

The learned head recovers more complete roles and fewer complete amounts on Geometry than the lookup. We test whether predictable constants explain the shortfall. Fix the Program head's role and direction. Only if the table agrees on both, substitute its ease cap or a gather ratio equal to the representation's lower bound of 1.1 (within 0.000001). Retain network estimates for other gathers. Compare this mixed policy with either replacement alone and all agreeing table medians. When a panel name prevents inference, every variant uses the address table for that drawing. This fallback is included in the reader control. A rejected drawing remains a failure.

On Geometry drawings require more complete instruction sets than the reader and the table, while preserving the reader's correct count on nonminimum gathers, before projecting the mixed policy. Report the Program generator separately. This exploratory gate is based on the preceding development results. It cannot establish held-out improvement.
