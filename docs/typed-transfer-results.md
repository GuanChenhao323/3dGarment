# More recovered instructions did not establish better garments

[Protocol](typed-transfer.md) · [Blind execution](../scripts/transfer_typed_links.py) · [Independent verification](../scripts/verify_typed_transfer.py) · [Paired checks](../scripts/check_typed_transfer.py)

The [structural experiment](typed-links-results.md) showed a local gain at matching slot names on the drawings selected by Typed. This intervention changes both the drawing source and the way we identify corresponding seams. It asks if the predicted operations help on a common generated drawing. The model never receives a reference panel, edge, seam or declaration.

## Common inputs

The Joint planner produces all panel slots and partners from a single image. We use its [Free drawing](neutral-joint-results.md) before any length compensation. This gives 181 complete geometric correspondences and 10,138 matched seams out of 14,266 targets. These are the same for all methods. The 184 complete drawings in the two-pass closure experiment have different starting coordinates.

Typed and Shuffled condition on the selected bundle. Mode uses the most common training vector for that bundle. All three take amounts from the same training medians conditional on the vector. Separate, Categorical and Equal are the archived controls. Each method receives the same projection with a maximum 10 mm L1 vertex displacement. All 500 designs reached the solver in every arm. We accepted no changed reference correspondence or archived control result in replay. Each projection was sealed before grading.

## Results

| Policy | T2 | Strict | Verified | Complete instructions | Joint success | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal |101|68|66|41|35|76|.740744|.768760|
| Separate |123|89|87|60|52|73|.742812|.768804|
| Categorical |114|86|80|96|76|71|.743079|.767231|
| Mode |109|86|84|89|74|72|.742356|.766754|
| Shuffled |100|75|72|82|69|74|.741460|.768093|
| Typed |112|85|80|94|76|72|.742927|.767457|

Strict requires T2 and complete matching. Verification adds cutting, directed residual and rematching checks. Joint success additionally requires recovery of all reference requests within tolerance and execution of the predicted program. The instructions column checks recovery alone. The three new methods share the same proposal geometry, pairing and available reference matches. The final coordinates and rematched stitch F1 can differ.

* **Typed against Mode.** The operations agree on all stitches of 245 designs. Across all 500, Typed gained three joint successes and lost one. The difference was +0.4 percentage points (95% design interval −0.4 to +1.2, 325-graph interval −0.40 to +1.43). Independent verification gained four and lost eight (−0.8 points, design −2.2 to +0.4, graph −3.15 to +0.91). Mean IoU and F1 rose by .000571 and .000702. Both intervals for each fidelity difference cross zero.
* **Typed against Shuffled.** Joint success gained eight and lost one (+1.4 points, design +0.4 to +2.6, graph +0.19 to +2.85). Verification gained ten and lost two. Pairing F1 decreased by .000636. A real image-label association helps here even though the simpler lookup remains competitive.
* **Typed against Categorical.** Three joint successes unique to each led to identical totals. Neither result warrants adopting the larger structural classifier for this task.
* **Unseen contours.** Six of 111 had complete correspondence before projection. None of the six methods verified any of the 111. Only four complete instruction sets were recovered by Typed. This result is specific to these drawings and the frozen projection.

## Why the local gain is insufficient

Under geometric matching, Typed correctly specified 8,594 requests and Mode 8,452. The difference of 142 consists of 58 more equalities, 65 more ease instructions and 19 more gathers. Typed repaired 4,750 and harmed 93 initially matched seams, against 4,651 and 110 under Mode. These are seam counts. A single outstanding failure can still invalidate the entire garment.

We checked the four discordant joint outcomes. Among the three gains, Mode missed only the reference instructions twice and failed all three checks once. On the one loss Typed failed both verification and instruction recovery while satisfying its own requests. Equal or improved counts on local seams cannot substitute for those checks. The [replacement criterion](../reports/typed_transfer_decision.csv) failed on paired evidence and verification. Keep Mode as a required control.

[All outcomes](../reports/typed_transfer_scores.csv) · [Paired intervals](../reports/typed_transfer_pairs.csv) · [Mutually exclusive failure counts](../reports/typed_transfer_reversals.csv). The reversal analysis is descriptive. Its reference, instruction and own columns correspond to geometric verification, full reference instruction recovery and compliance with the emitted program. The paired table uses higher and lower for numerical changes, including metrics where lower is better. Differences are scaled by one million.

## Reproduction

Use the environment and twice function in the [structural replay](typed-links-results.md#replay) and its sealed predictions. The fixed controls come from the original neutral study. The first two invocations are for fresh outputs. The last two commands recheck sealed results.

```bash
twice scripts/transfer_typed_links.py "${d[@]}" "$star"
twice scripts/verify_typed_transfer.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/verify_typed_transfer.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/check_typed_transfer.py "$star" --published
```
