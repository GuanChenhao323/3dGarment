# What does executing a non-equality request add?

[Protocol](exempt-seams.md) · [Blind projections](../scripts/exempt_seams.py) · [Independent grading](../scripts/grade_exempt_seams.py)

The [original comparison](paired-fidelity-results.md) showed that an explicit program can avoid a damaging length correction. This leaves a simpler explanation for some of the improvement. A solver that recognizes *where to leave a seam alone* can avoid equalizing it without knowing either the donor or the ratio.

## Relation to other representations

[GarmentCode](https://arxiv.org/abs/2306.03642) handles unequal interface lengths when flattening abstract joins. Its [interface implementation](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py#L90-L109) computes projected lengths for ruffled sections by dividing physical lengths by the specified coefficient. [SewFusion](https://arxiv.org/html/2609.23548v1) separates generation of discrete structure and panel geometry. [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) found that matching panel heights in a fabrication workflow can leave curved edges requiring manual alignment. Our question concerns the meaning of a predicted pair after it has been generated. For an intentional gather, the solver can exempt the pair from equality or enforce the directed relation between donor and receiver. We compare these two choices on identical predicted contours.

## Shared input and independent verification

The Program adapter generated all panels and stitch references from a single image per input. The 500 development inputs include the 32 generation failures and 11 further cases with no matched request. No reference correspondence entered the projections. Equal optimizes all stitch pairs as plain joins. Ratio omits equality whenever the longer generated curve measures at least 1.1 times the shorter one. It uses no learned operation labels. For each of two instruction sources, Mask keeps just the predicted equalities and Full executes every instruction. The lookup source is the original Procedure table learned from 10,000 training examples. The emitted source uses the generated codes. Adding only ease or only gathers to the emitted mask separates the two families.

Mask removes omitted operations from both the objective and the guard against damaging already satisfied requests. A vertex on an omitted stitch may move due to a neighboring stitch. The independent evaluator still checks every original target match, with the same equality fallback on unmatched generated pairs. It does not treat an exemption as a correct type or a satisfied join. A verified design must have complete initial correspondence, pass T2 and the cutting check, satisfy the independent directed tolerances and retain the full directed mapping on geometric rematching. The comparison shares the 10 mm vertex budget. Omitting instructions after generation saves no image decoding cost. The experiment cannot establish that a separately trained binary predictor would achieve the same results.

## Preserving a drawing and correcting it

![Eight policies on all inputs and the 22 original T2 gains](../paper/exempt_seams.svg)

| Policy | T2 | Verified | Repaired seams | Newly failing seams | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 96 | 59 | 347 | 143 | 0.6703 | 0.6129 |
| Ratio | 105 | 70 | 357 | 45 | 0.6736 | 0.6169 |
| Lookup mask | 105 | 71 | 296 | 15 | 0.6730 | 0.6142 |
| Lookup full | 104 | 73 | 296 | 59 | 0.6719 | 0.6097 |
| Emitted mask | 105 | 71 | 316 | 14 | 0.6729 | 0.6141 |
| Add ease | 110 | 75 | 335 | 17 | 0.6724 | 0.6135 |
| Add gather | 103 | 72 | 311 | 135 | 0.6716 | 0.6103 |
| Emitted full | 108 | 76 | 332 | 140 | 0.6712 | 0.6105 |

Every row has 500 scheduled designs. Repairs and harms count matched seams whose verdict changes from the initial drawing, including warnings as passing. A table difference in harm counts is a net difference. F1 can change even when predicted stitch indices are fixed because the geometric assignment is recomputed. The addresses occur in the same order. Relative to canonical Equal, Lookup and Emitted reverse the operands of 6,516 of 9,490 and 6,848 of 9,555 equalities, respectively. Within each source the operands are identical in all retained operations. There were no solver failures. See [all scores](../reports/exempt_scores.csv) and [ordering checks](../reports/exempt_summary.csv).

Both masks preserved all 16 stationary T2 gains over Equal without moving any vertices. Fifteen verified. Ratio retained 13, of which 12 verified. On the six [original active gains](../reports/exempt_original.csv), either mask retained two T2 passes and verified none. Emitted full verified four. These subsets were defined by the original comparison. They cannot estimate the overall gain from execution.

## Paired comparisons

Full execution of the emitted program verified five additional designs and lost none versus its mask. The change was +1.0 percentage point with a 95% paired percentile interval of +0.2 to +2.0 points (10,000 design resamples, seed 1212). This passes the registered development screen. Only five pairs changed. With no observed loss the bootstrap cannot generate one. An additional two-sided exact test conditional on the five discordant pairs gives 2 / 32 = 0.0625. The result warrants replication. T2 gained six and lost three, a change of +0.6 points (−0.6 to +1.8). Mean IoU fell by 0.001695 (−0.002398 to −0.001013), and F1 changed by −0.003577 (−0.008035 to +0.000781).

The [family interventions](../reports/exempt_effects.csv) attribute four verification gains to adding ease alone and one to adding gathers alone. The corresponding T2 gains split five and one. All three T2 losses occurred with gathers. No switch between Mask and Full required both families. This identifies the incremental effect of executing those requests together with the solver guard. It leaves the contributions of type, direction and numerical precision entangled.

The two masks verified exactly the same designs and exchanged one T2 pass each. Each mask gained three and lost two verifications relative to Ratio. Executing the lookup table added two verifications over its mask and lost none. Emitted full gained five and lost two against Lookup full (+0.6 points, −0.4 to +1.6). The [paired results](../reports/exempt_pairs.csv) give little evidence that the model outperforms the table. Ratio had the highest mean overlap and F1 and repaired the most matched seams. The verification gain of a single design from adding gathers to Add ease, alongside a net 123 more harms, motivated [selective execution](selective-gathers.md).

## Replay

Use the private environment and `twice` function in [the structural study](typed-links-results.md#replay). Start from the [500-image generation and address projections](paired8-results.md#reproduction) and the [paired fidelity audit](paired-fidelity-results.md#reproduction). Set `Large` to the 8B study root, `Validation` to its sealed development outputs and `Refs` to the original validation references. This replay uses the 8B split under `Large/paired`. For a fresh run, make and seal the first eight and all 500 blind projections before grading. For an existing archive run just the final grade check and plot after setting the paths.

```bash
export CUDA_VISIBLE_DEVICES=""
addr="$Large/address_65cde9b2/canonical_fd036c34"
args=("$star" "$Large/paired" "$Validation" "$addr/inputs/generated")
checks=("${args[@]}" "$addr/grade/generated" "$Refs")
twice scripts/exempt_seams.py "${args[@]}"
twice scripts/grade_exempt_seams.py "${checks[@]}"
nice -n19 "$py" -B scripts/grade_exempt_seams.py "${checks[@]}" --published
"$py" -B scripts/plot_exempt_seams.py
```

The [daily log](../reports/daily/2026-12-19.md) records the pilot and full receipts. The published check validates input hashes, restores coordinates, checks the operation subsets and displacement bounds, and replays independent assessment. The source grades for previously evaluated projections are reused only for the same image, original drawing and coordinates. No private patterns, references or case records enter the repository. The reserved 2,000-design comparison remains separate.
