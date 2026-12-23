# Can smaller steps preserve the generated design?

[Protocol](port-contraction.md) · [Steps](../reports/port_contract_steps.csv) · [Scores](../reports/port_contract.csv) · [Paired outcomes](../reports/port_contract_pairs.csv) · [Decision](../reports/port_contract_gate.csv)

For each panel we multiply its solved vertex and curved-edge displacement by one scalar. If an edge changes length by Δ, its length at scalar α is L + αΔ. For a stitch with slopes l and h and predicted lengths x and y we impose lx − y ≤ t and y − hx ≤ t. For a gather both slopes are the reciprocal of the predicted gathering ratio. The allowance t is the larger of 2.99 mm and the accepted residual. Minimizing the sum of scaled vertex L1 motions gives a linear program. The shared control ties all scalars. Every accepted drawing is reconstructed and checked at 3 mm, including panel validity guards.

| Late policy | Reduced movement | T2 | Verified | Joint | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw with Late list | — | 11 | 10 | 9 | .756961 | .812257 |
| Complete | — | 111 | 76 | 68 | .756826 | .809614 |
| Shared fraction | 10 | 111 | 76 | 68 | .756833 | .809614 |
| Per-panel fractions | 49 | 107 | 73 | 65 | .756913 | .809771 |
| Complete equality with Late list | 0 | 93 | 58 | 49 | .757036 | .811492 |

All outcomes include 500 inputs. The joint column always evaluates the attached Late list. Executing and scoring equality as the proposed list instead gives 36 for the final row. Neither contraction changed the equality drawings. No proposed shortening required fallback.

The per-panel variant saved 851.156 mm summed over vertices and inputs. Relative to Complete it gained one T2 pass and lost five. It lost three complete programs and gained none. Mean F1 increased by .000157 with a grouped interval of [−.000535, .000823]. It remained .002486 below raw. The shared variant changed no F1 score. Both failed the registered checks. In the 111 unfamiliar contours only one joint success remained under each variant. On the 42 unfamiliar graphs the acceptance rule retained no predicted edit and no joint success was observed. Contraction has no means of replacing an incorrect graph.

Use the [server variables](port-panel-results.md#replay). In a fresh run use `--first` and then no flag for each line in sequence. For replay use

```bash
"${cpu[@]}" "$s/port_contraction.py" "$ft" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_port_contraction.py" "$ft" "$star" "$paired" "$refs" --published
```
