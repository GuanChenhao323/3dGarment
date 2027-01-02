# S510. Which predictions prevent recovery of the sewing program?

[Predefined substitutions](packed-image-interventions.md) · [Totals and address F1](../reports/packed_intervention_scores.csv) · [Paired effects](../reports/packed_intervention_pairs.csv) · [Implementation](../experiments/structure/packed_interventions.py)

All rows use the reference number of edges. We obtained the underlying scores again from the two S509 checkpoints and verified the count-conditioned plans, drawings and grades exactly. We changed subsets of the end, role, compatibility and flip scores. The curve and command outputs at each position were frozen. An intervention can change which positions are used for a command and which edges share a panel. No change in the model's predictions should be inferred from these comparisons.

| Additional reference information | Signed Plain / 500 | Signed Program / 500 | Signed Plain / 111 | Signed Program / 111 | Complete Plain / 500 | Complete Program / 500 |
|---|---:|---:|---:|---:|---:|---:|
| None | 45 | 33 | 0 | 0 | 15 | 27 |
| Cuts | 48 | 33 | 0 | 0 | 15 | 27 |
| Roles | 74 | 68 | 0 | 0 | 25 | 40 |
| Cuts and roles | 115 | 122 | 0 | 0 | 34 | 61 |
| Also partners | 138 | 142 | 2 | 0 | 40 | 71 |
| Also physical flips | 500 | 500 | 111 | 111 | 67 | 91 |

## Failure localization

Program recovered the same 33 signed orders when supplied with cuts alone. With roles alone it gained 38 and lost three. Adding cuts to the supplied roles gained another 54 with no losses. The combined intervention restored 89 more signed orders than supplying only the edge count. These effects depend on one another.

The 111 unfamiliar contours give a different picture. Even with cuts and roles provided, Program recovered only two panel multigraphs, one unsigned sewing order and zero signed orders. Mean address pair F1 reached 0.403. With true partners, all 111 unsigned orders passed by construction but none had every flip correct. Plain recovered two. On the 42 new multigraphs both recovered zero even with true partners. These results motivate checking a partner-conditioned flip rule under the registered decision. Large gains from setting flips last cannot establish that flips cause more failures than partners. Most designs already failed at partner prediction.

With all discrete structure provided, Program recovered the operation types on 103 of 500 designs, all donors on 101 and all amounts within tolerance on 91. Among the 111 unfamiliar contours only five passed even the type check. The equality control passed on seven. On the 42 new multigraphs Program passed zero and equality passed one. Thus a perfect structural intervention alone cannot make the current command predictions generalize. These figures are conditional outcomes, not a bound for a different model whose command predictor can read both edges.

## Reproduction

After [S509](packed-image-results.md#reproduction), verify the full study with the following command. On an empty output archive run the eight-case pilot, replay, full creation and verification in the same order as S509.

```bash
"${cpu[@]}" -m experiments.structure.packed_interventions "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$HOME/sim_outputs/visual_a15c70a/features" "$refs" --full --published
```

Full receipt `4d25a21d47fa8832afc377ff2c99397f85749d9eb64ed1132ce4e8f7dbb0823d`.
