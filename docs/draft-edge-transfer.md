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

### Which substitution changed the outcome?

| Geometry adapter policy | All instructions | Correct seams | Correct ease | Correct gathers | Correct nonminimum gathers |
|---|---:|---:|---:|---:|---:|
| Reader plus fallback | 47 | 5,199 | 199 | 156 | 74 |
| Replace ease caps | 54 | 5,211 | 211 | 156 | 74 |
| Replace minimum gathers | 47 | 5,210 | 199 | 167 | 74 |
| Both replacements | 54 | 5,222 | 211 | 167 | 74 |
| Replace all agreeing amounts | 54 | 5,210 | 211 | 155 | 62 |
| Procedure lookup | 51 | 5,115 | 216 | 122 | 29 |

The table uses all 388 development images. The reader now fills 10 unknown-name cases using the table, accounting for 165 extra correct seams relative to abstention. Complete role recovery stays at 81 for every neural variant. Substituting ease caps alone gained seven complete sets and lost none. The mixed policy changed 452 amounts. It gained seven sets without a loss against the reader, and three without a loss against lookup (paired p = .25 against lookup). The minimum-ratio substitution improved individual seams without increasing aggregate full recoveries. Replacing every agreeing amount lost 12 correct nonminimum gathers compared with the mixed policy. On the Program adapter's 388 outputs, the mixed policy recovered 53 complete sets versus 48 for both the reader and the table.

[Substitutions](../reports/draft_amounts_scores.csv) · [Paired changes](../reports/draft_amounts_pairs.csv)

### Execution protocol

The mixed policy cleared the exploratory gate on Geometry. Execute it and the fallback reader on both generators' unmodified drawings under the original 10 mm motion limit. Replay the original Procedure coordinates on the pilot, then reuse exact operation matches. The checker uses the original fixed evaluator. Its two general request slots accept Reader and Mixed. The archived slot map records this translation and we exclude the evaluator's table-coverage fields. Recheck all original policies for the first eight images and replay equality and native emissions throughout. Preserve rejected designs in T2, verification, joint success, mean panel IoU and stitch F1. Compare Mixed primarily with Procedure on Geometry, with Reader to isolate substitution, and against native emissions on Program where available. Assess repairs and new failures on each drawing's initial assignment and check assignment stability again after projection.

```bash
twice() {
    python "$@" --first
    python "$@"
}
twice scripts/compose_draft_amounts.py "$validation" "$generated" "$head"
twice scripts/grade_draft_amounts.py "$validation" "$refs" "$lookup" "$head"
twice scripts/solve_draft_amounts.py "$validation" "$generated" "$head"
twice scripts/check_draft_execution.py "$validation" "$refs" "$generated" "$lookup" "$head"
```

## After execution

[Counts and mean fidelity](../reports/draft_execution_scores.csv) and [paired differences](../reports/draft_execution_pairs.csv) include all 388 development images. Verified requires complete correspondence, T2, valid cutting geometry, directed tolerances and stable rematching. Joint also requires correct instructions and satisfaction of the issued requests. Reader uses the same unknown-name fallback as Mixed.

| Drawing and policy | T2 | Verified | Joint | Repaired / harmed seams | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Geometry, equality | 72 | 47 | 24 | 318 / 130 | .6778 | .6181 |
| Geometry, Reader | 76 | 55 | 45 | 288 / 43 | .6794 | .6179 |
| Geometry, Procedure | 78 | 54 | 45 | 194 / 52 | .6797 | .6168 |
| Geometry, Mixed | 77 | 55 | 48 | 275 / 40 | .6794 | .6180 |
| Program, original emission | 82 | 58 | 48 | 237 / 113 | .6682 | .5996 |
| Program, Reader | 79 | 55 | 44 | 233 / 53 | .6689 | .5995 |
| Program, Procedure | 79 | 56 | 43 | 212 / 50 | .6691 | .5979 |
| Program, Mixed | 79 | 56 | 47 | 229 / 51 | .6689 | .5996 |

On Geometry, Mixed gained two verified designs and lost one versus Procedure (+0.26 percentage points, 95% paired interval −0.52 to +1.29, exact p = 1). Its mean panel IoU decreased by .000279 and stitch F1 increased by .001159. Both paired intervals include zero. On Program, Mixed gained one verified design and lost three versus the original emission. We have no evidence of a whole-design advantage over the existing predictors.

### Which improvements change the paper pattern?

The [paired partition](../reports/draft_recovery_scores.csv) compares Mixed against the method named in each row. Gained and lost refer to full instruction recovery before execution. Every Geometry design with a fully recovered instruction set under either Mixed or Procedure had identical projected vertices across those two policies (51 shared successes and three Mixed gains). All three gains were already independently verified under Procedure. The two verification gains and one loss occurred among designs where **neither** recovered all instructions.

Against Reader, Mixed gained seven full instruction sets on Geometry. Four of those had identical coordinates. Three changed coordinates, with no change in verification. Three of the seven became joint successes. These distinctions matter for edits because an inactive allowance can survive in a pattern without moving a vertex. They do not demonstrate edit success, which we [checked separately](activate-ease.md).

Reproduce the partition after scoring with `twice scripts/audit_draft_recovery.py "$head"`.
