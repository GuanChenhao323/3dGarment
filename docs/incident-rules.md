# Can predicted instructions coexist with the reference program?

The [coordinate ablation](design-pooling.md) left a question unanswered. On 93 unseen graphs containing a nonmodal gather, none of the six sets of drawings admitted both the reference program and the predicted instructions. To isolate instruction errors, we restore the original outlines, then test whether using adjacent seams can improve the predictions. The two experiments have different information budgets.

## Supplied actions and original geometry

The [supplied-action run](plain-limits.md) gives the image model the correct anonymous action sequence, including panel boundaries and partners. It predicts roles and amounts without access to the reference lengths or labels. We retain those predictions and evaluate them at known addresses, once on the original outlines and once on the direct residual drawings. This diagnostic does not measure autonomous generation.

Let F be the set of drawings that meet the reference instructions within the [existing solver](../scripts/free_boundary_lengths.py). Each vertex may move 10 mm in L1, sewn edge directions are fixed, free straight edges can turn and a directed seam residual may be at most 3 mm. For an instruction set P we ask if any drawing in F also satisfies P. Infeasibility is specific to this motion model. Feasibility alone does not certify clean cutting, stable rematching or physical assembly.

We assign each seam to exactly one class before making substitutions.

* **A, amount** includes seams where both instructions call for gathering with the same donor. Supply the declared ratio.
* **R, role** includes missing, spurious or reversed gathers. Replace the entire instruction on such a seam. For a missing or reversed gather this supplies its amount as well. R cannot be interpreted as an isolated categorical classifier effect.
* **E, ease** covers the remaining pairs. Replace equality or ease with the reference instruction.

The constraints of F are retained in every test. Replacing a prediction with the corresponding declaration removes an extra constraint. We check monotonicity for all nested subsets. An additional sensitivity check replaces only A with 1.10. Every comparison uses the same addresses. We evaluate all 111 unseen graphs, with 93 containing a declared gather ratio different from 1.10 after rounding to five decimals. Seven of these 93 already have empty F on the original outlines. They stay in the totals.

| Substitution | Original, nonmodal / 93 | Drawn, nonmodal / 93 | Original, remaining / 18 | Drawn, remaining / 18 |
|---|---:|---:|---:|---:|
| None | 0 | 0 | 12 | 11 |
| A | 21 | 2 | 12 | 11 |
| R | 5 | 2 | 18 | 12 |
| E | 0 | 0 | 12 | 11 |
| A + R | 86 | 6 | 18 | 12 |
| A + E | 21 | 2 | 12 | 11 |
| R + E | 5 | 2 | 18 | 12 |
| A + R + E | 86 | 6 | 18 | 12 |
| Modal value on A only | 0 | 0 | 12 | 11 |

The [full factorial table](../reports/instruction_joint_111.csv) separates two problems. Of the 86 reference-feasible source designs with nonmodal gathers, 21 recovered with A alone, five with R alone and **60 required both**. The corresponding counts for the six feasible generated designs were two, two and two. Supplying the original outlines alone did not repair any of the 93. Correcting the instructions alone on generated outlines left 87 infeasible.

### How local are the conflicts?

For each pair of edges we compute the fixed-direction length intervals under the movement budget, ignoring all other edges. For a gather with donor length x, receiver y and ratio r, the constraint is |x/r − y| ≤ 3. For ease e, x/(1+e) − 3 ≤ y ≤ x + 3. Equality uses e = 0. In canonical edge order, each constraint gives an affine lower and upper bound on y as a function of x. Intersect every lower bound with every upper bound and with the length box. An empty interval is a certificate that no change elsewhere can satisfy this seam in the current model. Tests compare the elimination with a separate two-variable linear program.

In the [conflict counts](../reports/instruction_conflicts_111.csv), a category is necessary if leaving it unchanged after replacing all others prevents feasibility on a reference-feasible design. Among the 86 eligible original designs, A was necessary in 81. An isolated conflict was sufficient to explain 80 of those cases (451 seams). R was necessary in 65, all explained by isolated conflicts (326 seams). Both counts can include the same design. E was necessary in zero designs under this tolerance. This does not establish that ease is irrelevant to fit.

## Learning from adjacent stitches

[PatternGSL, Section 3.2](https://arxiv.org/html/2606.24564v1) describes indexed stitch references and orientation. The [GarmentCode interface implementation](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py) represents ruffle coefficients over sections of an edge sequence. This suggests testing adjacent stitches as evidence for a shared manufacturing decision. Adjacency does not imply common intent. We do not assume that two consecutive edges must use the same coefficient. The model receives no interface identifiers or component names.

Each ordered seam has four endpoint vectors, each containing 96 frozen image-conditioned decoder features and two predicted coordinate values. A shared 392-to-64 SiLU layer embeds both directions. On each side of the seam, gather up to two directed embeddings for other stitched edges that touch either endpoint on that panel. A free edge interrupts the chain. The final network receives the directed embedding, both side means and the two neighbor counts scaled by one half. A 64-unit SiLU layer predicts a neutral score, a directed gather score and a log ratio. We average the two neutral scores and compete that value against the two donor directions. Predicted ratios have a floor of 1.10. As in the archived independent baseline, ease is treated as equality.

* Local zeros the context and counts.
* Adjacent uses the actual panel incidence.
* Permuted consistently renames the seams of the adjacency graph within each design while keeping endpoint inputs in place. It preserves side indices and the degree distribution. The permutation seed is 1212 plus twice the seam count. Small graphs can retain some connections.

All three models use the same initialization, optimizer and batch order. The loss is 0.4 times three-class cross entropy plus smooth L1 on the declared donor log ratio (beta 0.05, zero for other seams), averaged across seams. The [training script](../scripts/train_incident_rules.py) checks the 18 orders against the frozen model. Each epoch has 313 updates, 301,662 seams and 55,096 gathers from 10,000 training designs. AdamW uses weight decay 0.01, cosine learning rate decay from 0.003 to 0.0003 and a unit gradient norm cap. Seed 1212 is shared. Local has fewer active weights. Permuted uses all context channels. Direct denotes the earlier independent classifier and amount head and serves as a historical control.

### Image-only results on 500 development designs

All arms use exactly the same [Plain actions](part-auxiliary.md), initial coordinates and solver. There were 15 generation rejections, 485 valid drawings and 177 complete matches. Every image counts toward T2, whole-design verification, IoU and stitch F1. Verification additionally requires complete reference matching, directed residuals within 3 mm, passing cut checks and stable correspondence after independent rematching. The [aggregate scores](../reports/incident_rules_500.csv) retain the original drawing metrics and failures.

| Model | T2 | Verified | Exact and verified | IoU | Stitch F1 | Fixed | New errors | Over after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 163 | 106 | 74 | 0.70410 | 0.71262 | 2,745 | 56 | 1,256 |
| Local | 161 | 101 | 70 | 0.70403 | 0.70985 | 2,761 | 53 | 1,237 |
| Adjacent | 163 | 103 | 71 | 0.70412 | 0.71038 | 2,779 | 54 | 1,220 |
| Permuted | 138 | 84 | 52 | 0.70391 | 0.70780 | 2,722 | 94 | 1,317 |

Before projection, 3,945 of 8,980 matched seams exceeded tolerance. On the same matched seams, 1,082 reference operations called for gathering. Adjacent predicted the correct donor on 871, missed 196, reversed 15 and added 157 false gathers. Local got 860 correct, missed 200, reversed 22 and added 160. Of 8,574 seams that could individually meet the reference under the length box, adding the predicted instruction ruled out 514 for Adjacent and 521 for Local. Within that count the amount conflicts went from 305 to 307. This diagnostic cannot establish global feasibility.

The [paired comparisons](../reports/incident_rules_paired_500.csv) use 10,000 design resamples with seed 1212. Adjacent gained four verifications and lost two against Local (+0.4 percentage points, 95% interval −0.4 to +1.4). The change in T2 was +0.4 points (−0.8 to +1.6). Adjacent gained 21 verifications and lost two against Permuted (+3.8 points, +2.0 to +5.8). A corrupted input can be harmful even if adding a correct input brings little benefit. Against Direct, Adjacent gained one verification and lost four (−0.6 points, −1.6 to +0.2). All four arms verified three of the 111 unseen graphs and recovered zero of those graphs exactly with verification. The intervals do not include training-seed variation.

The [family breakdown](../reports/incident_rules_family_500.csv) shows one verified Adjacent output on 303 nonmodal designs versus zero for each control. Only 62 had complete matching. We inspected the single gain on the server. Its graph was represented in training and its generated cyclic structure did not match the target exactly. All four models correctly identified the four gather donors among 12 matched seams. The largest directed residual among those four gathers was 3.992 mm after Local projection and 2.913 mm after Adjacent projection. This isolated threshold crossing is weak evidence for generalization.

### The same models on the supplied actions

We delete all relation codes before feature extraction and require the action stream to match exactly. The [original-outline replay](../reports/incident_rules_source_111.csv) uses the exact same models as the image-only comparison. All 93 nonmodal designs and all 971 of their reference gathers contribute to the local counts. A role is correct only if the predicted gather points to the right donor. Joint feasibility uses all 93 designs, including the seven that already fail the reference test.

| Model | Right donor | Missing | Extra | Reversed | Needs role correction / 86 | Needs amount correction / 86 | Joint / 93 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 751 | 178 | 177 | 42 | 65 | 81 | 0 |
| Local | 727 | 201 | 155 | 43 | 63 | 77 | 2 |
| Adjacent | 738 | 190 | 155 | 43 | 57 | 78 | 3 |
| Permuted | 709 | 223 | 156 | 39 | 65 | 77 | 2 |

Relative to Local, Adjacent gained two jointly feasible designs and lost one. It reduced the number requiring a role correction by six but added one requiring an amount correction. Each of the 83 remaining reference-feasible failures had an isolated conflict. With a different predicted program, E can matter too. Four Adjacent designs still failed when E alone was left unchanged. Among the remaining 18 designs, Local and Adjacent each reached 13. These results use supplied actions and original outlines.

## Decision

Keep Direct as the current control. We cannot attribute a dependable whole-design benefit to this neighborhood readout. On the 303 nonmodal inputs, the frozen geometry admits all reference constraints in just 21 cases, and even [supplying declarations](plain-limits.md) verified only 15. A classifier alone cannot clear that limit under the frozen addresses and motion model. The separate original-outline test shows why improving only the initial drawing would also leave conflicts.

The next design should expose the predicted relation when the generator chooses both edge lengths, before their endpoints are fixed. Compare paired decoders on identical image features and action budgets. In the geometry-only arm predict two lengths. In the relation arm predict one receiving length, a donor direction and a multiplier, then derive the donor length. Compare identical projection and a neutral rule control. Check how this differs from [previous receiver messages](receiver.md) by requiring the two explicit length targets to participate in placing the endpoints. Measure the resulting length mismatch after panel closure. Reject an apparent gain if only the internal targets agree or if whole-design verification improves by losing outline fidelity or coverage. Use autonomous paths for the primary comparison, retaining the supplied-action diagnostic. The proposal's 2,000 paired test remains sealed.

## Reproduction

Use the Bash environment, `args`, `A`, `Rcv`, `V`, `W`, `PAIR` and `REF` from [design pooling](design-pooling.md#reproduction) and [the supplied-action check](plain-limits.md#reproduce-the-supplied-action-and-address-checks). Use an empty server home output directory. The first eight cases retain their original ranks and must agree with the full replay. No test split is needed.

```bash
set -e
C="$V/incident"
mkdir -p "$C"
for flag in --first ""; do
  "${py[@]}" scripts/audit_instruction_conflicts.py "$PAIR" "$W/given" "$W/addresses" "$C/factors" $flag
done
"${py[@]}" scripts/train_incident_rules.py "${args[@]}" "$C/small" --small
draw=("$A/full/pred" "$Rcv/full/draw" "$V/draw")
"${py[@]}" scripts/draw_incident_rules.py "${args[@]}" "$C/small" "${draw[@]}" "$C/pilot" --first --workers 2
"${py[@]}" scripts/train_incident_rules.py "${args[@]}" "$C/full"
for flag in --first ""; do
  "${py[@]}" scripts/draw_incident_rules.py "${args[@]}" "$C/full" "${draw[@]}" "$C/draw" --workers 3 $flag
  "${py[@]}" scripts/grade_incident_rules.py "$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$W/replay" "$C/draw" "$C/grade" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/check_incident_source.py "${args[@]}" "$C/full" "$PAIR" "$W/given" "$C/factors" "$C/draw" "$C/source" $flag
done
```

We corrected a collision between the protocol digest and the source geometry field in the original factorial archive. Recomputing with separate fields gave identical per-design diagnostics and byte-identical CSVs for the first eight and all 111 designs. The blind grade started at 3a936e5c, before the serialization repair in 4888e4f6. Its imported interval and type checks did not change. The source replay uses the corrected archive.

The six published CSVs are aggregates. Run `python -B -m unittest discover -s tests -p test_incident_tables.py` from the repository root to verify their accounting. Per-design instructions, source geometry and model files stay on the server.

The [matched length experiment](closed-lengths.md) trains through the vertex update and checks whether agreement in the target lengths survives in the generated curves.
