# What survives the change from a sewing graph to a drawing?

[Ordered test](ordered-drawings.md) · [Cost test](ordered-correspondence.md) · [Sensitivity test](ordered-sensitivity.md)

**The largest same-drawing gain concerns which operation to apply.** On the 182 Program drawings whose sewn order and flips match, emitted commands get every operation type right on 141 designs. The Procedure lookup gets 117. The gap narrows from 24 designs to eight after checking donors and numerical amounts. Requiring all boundary edges cuts the gap to four. Geometry with Procedure recovers two more complete programs than Emitted under the full-boundary test.

![Paired changes in the number of designs passing each program check](../paper/ordered_drawings.svg)

## One coherent match per drawing

We use the same 500 image inputs including all failures. Both 8B adapters generate their own panel outlines and partners. The [ordered checker](../scripts/audit_ordered_instructions.py) follows each cyclic successor and stitch partner, preserving flip. It can rename panels and rotate the starting edge of each boundary. A match must preserve *all* required operations on a single assignment. A garment cannot pass by choosing a different assignment at each seam. For the last stage the independent receiver tolerance is 3 mm. We also checked the structural verdicts by canonical graph keys.

- **Sewn** retains the cyclic order of sewn edges and keeps isolated panels. It removes unsewn edges entirely, losing their locations as well as their subdivision counts.
- **Boundary** preserves the entire cycle, including every free edge. It does not constrain coordinates, curvature or lengths outside the instruction test.
- **Geometric** is the original shape-based transfer. It can succeed without a full cyclic match, and it can disagree with the assignment that best recovers the program.

Each cell below gives cumulative counts for structure, operation type, donor and amount. The [data](../reports/ordered_drawings.csv) include equality and Length controls. Typed is the original smaller discrete planner, with separate training and no coordinate evaluation in this table. Its four sewn counts reproduce its [earlier evaluation](panel-blocks-results.md).

| Drawing and commands | Sewn | Boundary | Full instructions on geometric map | Joint |
|---|---:|---:|---:|---:|
| Geometry, Procedure | 189 / 122 / 116 / 82 | 122 / 85 / 82 / 60 | 70 | 63 |
| Program, Procedure | 182 / 117 / 111 / 78 | 109 / 78 / 75 / 54 | 64 | 58 |
| Program, Emitted | 182 / 141 / 132 / 86 | 109 / 86 / 82 / 58 | 67 | 64 |
| Typed | 296 / 212 / 199 / 113 | 180 / 136 / 129 / 74 | — | — |

Over Procedure on the same drawing, Emitted gained 28 and lost four at the sewn type stage, a net +24 [14, 35]. It gained 12 and lost four at the sewn amount stage, +8 [0, 16]. At the boundary amount stage it gained eight and lost four, +4 [−3, 11]. Relative to the independent Geometry model with Procedure, the corresponding net differences were +19 [6, 32], +4 [−5, 13] and −2 [−11, 7]. These are [paired descriptive intervals](../reports/ordered_policy_pairs.csv) in designs from 10,000 resamples of prompts, seed 1212. They do not account for training variability or repeated use of development data. [Other comparisons](../reports/ordered_other_pairs.csv).

## Which designs fail first?

On 303 designs containing a nonmodal gather, both generators recovered 71 sewn structures each. These sets overlapped on 62 designs. Emitted retained 44 after checking types, 41 after donors and three after amounts. Procedure on Geometry retained 26, 25 and one. Even allowing the evaluator to select one of the seven executed policies per image left 223 without a sewn structure, 31 more without the right types, four without the right donors and 41 without the right numbers. Four passed. [First failures](../reports/ordered_barriers.csv) partition each subset separately.

On 111 training-unseen signed contours, Geometry recovered no sewn structures and Program recovered two. Both of those failed the type check. On 42 training-unseen panel multigraphs neither 8B adapter recovered any sewn structures. This includes six and three generation failures respectively. Typed recovered four structures, all of which failed on operation type. These split definitions overlap. Neither is evidence by itself of a hand-designed style outside a component library.

## Why the two assignments disagree

For Emitted, 49 designs passed the boundary and geometric instruction tests together. Nine passed only the boundary test. Another 18 passed only the geometric test. All 18 failed at structural matching when retaining every edge, and all 18 had a complete sewn match. Seventeen also passed Joint. Free-edge fidelity is worth reporting separately even for a verified design.

We [minimized the sum of panel Chamfer distances](../scripts/ordered_correspondence.py) under two sets of constraints. First require a boundary isomorphism, then require it to preserve the whole program. A root edge fixes an entire component map. Each map pays for each panel once. Minimize over root images within a component pair, then solve a linear assignment of the components. Compare the resulting cost with the unconstrained optimum on the original centered samples.

Of the nine boundary-only successes, all nine had incomplete geometric correspondence. One admitted the original panel assignment. The other eight required positive additional cost even without operation labels, median 5.729 mm and maximum 16.111 mm **summed across panels**. No case required another cost increase to preserve commands. Running the original edge matcher within the selected structural panel map recovered eight of nine. The [analogous checks](../reports/ordered_costs.csv) recovered six of six on each Procedure control. These subsets were selected for disagreement.

## Does the evaluation change the comparison?

We therefore [replayed all 500 prompts](../scripts/ordered_sensitivity.py). When the two full boundary graphs admitted a correspondence, we minimized panel cost under structure alone, independently on the original and solved drawings. The panel selector receives no command labels. The original geometric edge matcher still acts within the selected panel pairs. Where no isomorphism exists, the original score remains. This rule uses reference structure during evaluation. No pattern or solver output changed.

| Policy | Eligible | Complete match | Full instructions | Verified | Joint |
|---|---:|---:|---:|---:|---:|
| Geometry, Procedure | 122 | 141 → 159 | 70 → 76 | 76 → 82 | 63 → 69 |
| Program, Procedure | 109 | 126 → 143 | 64 → 70 | 73 → 78 | 58 → 63 |
| Program, Emitted | 109 | 126 → 143 | 67 → 75 | 76 → 81 | 64 → 69 |

No original successes were lost on these [four endpoints](../reports/ordered_sensitivity.csv). The panel map changed on 19 inputs for each drawing source before projection. The [change in the paired Joint difference](../reports/ordered_sensitivity_pairs.csv) was zero against same-drawing Procedure and −1 [−3, 0] against Geometry with Procedure. Neither reached the five-design threshold. The primary results remain unchanged. The high rate of missing structures on unfamiliar graphs motivates work on graph generation before further adjustment of scoring or numbers.

## Reproduction

Use the saved [image archives and environment](gather-order-results.md#reproduction) including `a`, `data`, `star`, `refs`, `val` and `twice`. Also reproduce the [planner records](panel-blocks-results.md#reproduction) at the same private root. Here `data` is the paired directory from the edge study. The 8B loader separately checks the shared prompt, image and reference order.

```bash
twice scripts/ordered_drawings.py "$val" "$a" "$data" "$refs" "$star"
twice scripts/ordered_correspondence.py "$val" "$a" "$refs" "$star"
twice scripts/ordered_sensitivity.py "$val" "$a" "$refs" "$star"
```

On existing runs invoke each script once with `nice -n19 "$py" -B` in place of `twice` and append `--published`. Rebuild the chart from the public aggregates with `python -B scripts/plot_ordered_drawings.py`. The [daily log](../reports/daily/2026-12-20.md) records the receipts.
