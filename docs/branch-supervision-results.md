# S260. Supervision on the local branch missed its comparison criteria

[Protocol](branch-supervision.md) · [Training](../experiments/structure/train_branch_supervision.py) · [Autonomous decoder](../experiments/structure/predict_branch_supervision.py) · [Independent scores](../experiments/structure/grade_branch_supervision.py) · [Reproduction](branch-supervision-replay.md)

## Isolating the command from the connection

Let $s$ be the structural option at a panel pair, $r$ its vector of operation types and donor sides, and $h$ a refinement that also distinguishes minimum from larger gathers. Height trains a joint classifier. At a positive option its negative log probability already decomposes into a loss for $s$, one for $r$ conditional on $s$, and one for $h$ conditional on both. The extra objective therefore changes where an existing signal is applied. It provides no new label.

For branch scores $z$, the extra loss at an active option is

$$
\log \sum_{j : s_j=s} \exp z_j
- \log \sum_{j : s_j=s,\ r_j=r} \exp z_j .
$$

We add the sum over such options to the original joint loss with weight one and average over images. Options with a single directed vector contribute zero, even when more than one numerical refinement is available. The branch receives a gradient that redistributes mass within a connection. All other options have zero derivative from that term. Shared network weights can still affect layout scores.

Each fit used the same 2,035,164 parameters, initial weights, 10,000 training examples and 18 epochs. Of 181,942 positive panel-pair occurrences, 86,395 admitted more than one directed vector. Permuting labels within each structural option changed 33,301 auxiliary targets. Local and Permuted both applied the extra term to the window logits. Global applied it to the full-image branch. All three retained true labels for the joint loss. We decoded the sum of both branches exactly as in Height.

## Autonomous and fixed layouts

All 500 images produced valid plans under every model. Signed counts designs with the right cyclic sewing order and flips, allowing panel renaming. Directed also requires all types and donor sides under one correspondence. Full includes the numerical test at 3 mm. The last two columns count individual requests at their original named addresses out of 14,266. They use a different matching rule. [All metrics](../reports/branch_supervision_scores.csv).

| Layout | Reader | Signed | All types | Directed | Full | Named directed | Named 3 mm |
|---|---|---:|---:|---:|---:|---:|---:|
| Own | Height | 323 | 211 | 201 | 119 | 9,557 | 8,535 |
| Own | Local | 326 | 223 | 208 | 120 | 9,501 | 8,507 |
| Own | Global | 322 | 237 | 221 | 118 | 9,635 | 8,591 |
| Own | Permuted | 321 | 218 | 204 | 120 | 9,597 | 8,578 |
| Height | Local | 323 | 222 | 207 | 121 | 9,550 | 8,540 |
| Height | Global | 323 | 227 | 214 | 119 | 9,588 | 8,569 |
| Height | Permuted | 323 | 217 | 204 | 119 | 9,531 | 8,509 |

Local [gained 16 and lost nine](../reports/branch_supervision_pairs.csv) complete directed plans against Height on its own layouts. The difference was +1.4 percentage points with a descriptive contour bootstrap interval of −0.40 to +3.24. Against Permuted it gained 21 and lost 17. Against Global it gained 17 and lost 30. On identical Height layouts, Local gained 13 directed plans and lost seven against Height. These layouts were generated from the original images before this study.

Local lost 56 named directed requests on its own layouts. It matched 61 fewer named addresses. With the layout fixed, its directed deficit shrank to seven. The [target transitions](../reports/branch_supervision_changes.csv) show that on autonomous layouts Local recovered 230 equal-length commands at 3 mm and lost 258. Ease lost eight net hits and gathers gained eight. At fixed layout the corresponding net changes were +9, −5 and +1. When the application needs an intended edge pair, a gain in cyclic matching can coexist with fewer correct commands on those edges.

## Coverage and decision

On 111 unfamiliar signed contours, Local recovered nine directed programs against ten for Height, eleven for Global and nine for Permuted. On 42 new graphs only Global recovered a complete directed program, on one design. No model recovered a complete 3 mm program there. This study still uses the training vocabulary of local masks and links. It cannot demonstrate arbitrary new panel types.

The [registered decision](../reports/branch_supervision_gate.csv) rules out advancing Local to geometry or isolating its gradients on the strength of this result. Global's larger directed count motivated a [separate feasibility audit](branch-amount-reach.md) after inspecting this table. The 500 development images have informed previous model choices. These results give no new T2 or physical evidence.
