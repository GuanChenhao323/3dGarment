# S83. Does local agreement improve the ranking of cyclic boundaries?

[Protocol](ring-credit.md) · [Outputs](../reports/ring_credit.csv) · [Paired differences](../reports/ring_credit_pairs.csv) · [Uncapped local banks](../reports/ring_credit_upper.csv) · [Decision](../reports/ring_credit_gate.csv)

The original image score gives exact-match credit to a contact sequence. We replaced two terms by the expected overlap of local decisions at the same named slot. Single counts individual contacts. Pair counts adjacent contacts including the last-to-first transition. Each uses one directed command channel and one channel without commands. Plain uses two copies of the latter adjacent score. It is an ablation of scoring only. All four methods share the original typed anchor, budget and downstream command readout. All image features, training examples and final search limits are fixed.

The overlap uses a multiset of tokens. If one sequence contains a token twice and another contains it three times, its contribution to the intersection is two. Dividing the sum by the geometric mean of edge counts makes the self-score one. Signed image regression weights estimate the resulting similarity for a proposed state. This test does not change how numerical instructions are computed or how geometry is projected.

## Matched panel budget

| Score | Supported / 500 | First graph | First contour | First direction | First amount | Supported / 42 | First contour / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old | 319 | 315 | 187 | 138 | 75 | 8 | 1 |
| Single | 338 | 330 | 187 | 135 | 75 | 13 | 1 |
| Plain | 347 | 328 | 188 | 134 | 75 | 15 | 1 |
| Pair | 345 | 328 | 189 | 135 | 76 | 13 | 2 |

Each allocation spent 12,592 places across 500 images before reciprocal pruning. The surviving banks contained 10,887, 11,602, 11,391 and 11,407 local options respectively. No output list was empty. There were no capped searches or unresolved witness checks. All short lists remain in the denominator.

The advantage of Pair over Old was greatest for **availability**. It gained 39 feasible contours and lost 13, a difference of 5.2 percentage points with a descriptive 95% group bootstrap interval of +2.39 to +8.41. Among the first outputs it gained 22 exact contours and lost 20 (+0.4 points, −2.33 to +3.25). It gained five complete numerical programs and lost four (+0.2 points, −1.00 to +1.41). The graph improved by 13 hits, yet direction fell by three. The result does not warrant replacing the generator.

On 111 unfamiliar contours, Pair supported 38 targets, placed seven first, recovered all directions on three, and recovered all amounts on one. Among 42 unfamiliar graphs the corresponding counts were 13, two, one and zero. These are discrete checks of programs. They do not establish cutting feasibility or success after physical projection.

## Local rank without a global limit

At the diagnostic four-state ceiling, Old supports 335 contours. Removing its pairwise score redistribution before local allocation reduces this to 299, with nine gains and 45 losses. The same comparison on 42 unfamiliar graphs gives eight versus ten. The redistribution is useful on balance and can still discard a correct option on a particular design.

Single supports 364, Plain and Pair each support 378. On the 42 unfamiliar graphs the corresponding counts are 17, 20 and 18. There is no compelling evidence here that using operations to choose local boundaries improves coverage over adjacent contacts without roles. Both the proposed panels and final ordering change under Pair. The decisive follow-up is to hold each proposal bank fixed and swap the scoring objective. This distinguishes gains from better options from gains in choosing among feasible assemblies. No proposal policy was advanced to coordinate generation.

## Reproduction

Use the [S82 archives and environment](slot-ceiling-results.md#reproduction). Omit `--published` from the first command for fresh predictions. To grade them run the second with `--first` and then without a flag. For full replay use

```bash
"${cpu[@]}" "$s/ring_credit.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_ring_credit.py" "$ft" "$star" "$paired" "$refs" --published
```
