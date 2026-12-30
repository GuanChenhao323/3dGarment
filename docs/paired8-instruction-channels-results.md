# What did the five additional verified drawings recover?

[Protocol](paired8-instruction-channels.md) · [Intersection defining the five](verified-policy-intersections-results.md) · [Amount totals](../reports/channel_checks.csv) · [Paired differences](../reports/channel_transitions.csv)

These are retrospective checks on the same 500 image attempts from the 8B Program model. We selected the five because the full program verified and its equality-only subset failed. None supplies a new independent observation. Each program generated its own outlines and pairs. Every comparison here starts from those same outlines and pairs. The verifier uses independent declarations, including on seams omitted from the solver.

## Numerical arguments and the meaning of ease

The four ease cases passed when we restored just the ease commands alongside predicted equalities. The gather case passed when we restored just the gather commands. In this table each intervention starts from **all** emitted commands. Remeasurement uses the original drawing. The 1.10 replacement applies only to gathers. The final row changes the evaluation condition on the original output, leaving the projected coordinates untouched.

| Check | All 500 | Four ease | One gather | Other 495 |
|---|---:|---:|---:|---:|
| Verified under the emitted program |76|4|1|71|
| Joint under the emitted program |64|1|1|62|
| Verified after remeasuring ease |72|1|1|70|
| Verified after remeasuring gather |75|4|0|71|
| Verified after remeasuring both, preserving types and sides |71|1|0|70|
| Verified with every gather set to 1.10 |75|4|0|71|
| Also meets the explicit fixed-amount condition |69|0|1|68|

All five satisfied their own instructions after projection. Only two recovered the complete reference program within tolerance. The three remaining ease cases therefore illustrate the difference between a valid drawing under a permitted interval and accurate recovery of the drafting requests. Neither the measured gather nor the constant 1.10 reproduced the gather success. This rules out two simple replacements on one design. Other ratios could also succeed.

The stricter [ease check](ease-semantics-results.md) treats explicit coefficient pairs as specifying an amount within tolerance. It excluded seven of the original 76 verifications and one of the 64 Joint successes. It also excludes some reference seams, so the result measures sensitivity to the interpretation. We retain the registered scoring rule. The original [amount controls](../reports/paired8_amount_scores.csv) used a different Joint definition. We recomputed all intersections using the three requirements from the address study.

## What if the longer edge supplies the fabric?

We changed the donor on each directed instruction to the longer raw edge, breaking exact ties by address. We left traversal flips, addresses, equality order, types, amounts and the 10 mm L1 budget fixed. This differs from Length, which also changes the instruction source. Of 500 attempts, 32 were rejected at generation and 261 needed no change. We projected 207 changed programs, with no solver failures. Eleven attempts in each arm had no matched stitch. The new arm is a diagnostic control.

| Outcome | Emitted | Longer edge |
|---|---:|---:|
| Verified drawings |76|76|
| Joint passes |64|63|
| All instructions correct |67|64|
| Obeys own commands |156|158|
| T2 passes |108|107|
| T1 failures |38|38|
| Repaired / newly broken matched seams |332 / 140|329 / 143|
| Mean panel IoU |0.671157|0.671192|
| Mean stitch F1 |0.610480|0.611874|

**All 500 verification decisions agreed.** Four new T1 failures offset four recoveries. The rule changed 119 ease commands and 578 gathers. Of the 697 changes, 123 had a matched target of the predicted directed type. The emitted side was right on 94 and the longer-edge side on 29. The remaining 574 lack the match or correct type needed to compare sides. Counting all 697 as comparable would obscure the role of instruction type. There were 183 equal-length directed commands across all drawings, whether changed or unchanged.

Among the five diagnostic designs the rule reversed six ease commands on three drawings. All six originally had the correct donor. All five drawings still verified, with no changes to rounded IoU or F1. Joint fell from two to one. The only gather recovery had no side change. Thus the five examples support an execution effect against omission under the original evaluator. They do not establish that learned donor selection is necessary for geometric verification. Retain the emitted donor under the [decision rule](paired8-instruction-channels.md). The longer-edge policy did not improve verification and lost a Joint success.

[Scores](../reports/longer_donor_scores.csv) use counts except for IoU and F1, which are means in millionths over all attempts in each row. The ease and gather columns count reversed instructions and flip_hits counts independently correct sides on those reversals. The side column includes correct equalities. [Changes](../reports/longer_donor_changes.csv) subtract Emitted from Longer, with net summed across attempts. An increase in T1 failures means deterioration. The [amount differences](../reports/channel_transitions.csv) instead report original successes lost or gained against each alternative, with gain favoring the original.

## Replay

Use the same private inputs as the [address controls](paired8-results.md), amount controls and [equality exemption](exempt-seams-results.md). Set PYTHONPATH to include the repository and scripts. ROOT is the private study directory containing exempt_grade and ease_sensitivity. PAIR is the paired training and validation directory, VAL the frozen development run, DRAW and GRADE the generated address controls, and REFS the validation references. AMOUNT and CONSTANT point to the corresponding control results. No additional image generation is involved.

```bash
python -B -m experiments.structure.program_channel_evidence "$VAL" "$GRADE" "$AMOUNT" "$CONSTANT" "$ROOT" --published
python -B -m experiments.structure.program_longer_donor "$ROOT" "$PAIR" "$VAL" "$DRAW" --first --published
python -B -m experiments.structure.program_longer_donor "$ROOT" "$PAIR" "$VAL" "$DRAW" --published
python -B -m experiments.structure.grade_program_longer_donor "$ROOT" "$PAIR" "$VAL" "$DRAW" "$GRADE" "$REFS" --published
```

Omit the published flag for initial creation, retaining the order above. The projection stage takes no references or subsets. We repeated the first eight predictions and the first changed projection. The grading stage rechecked the original scores for the first changed attempt and all five selected designs, including the initial reference assignment. Every changed drawing received a new post-projection assignment. All private records remain on the research server.

| Stage | SHA-256 of completion record |
|---|---|
| Amount join | `e8ea8fca8f207e314cf606906c2e86df4a83d5a03d1b05fe0a9c35276495823d` |
| Projection | `701c92e42aba8ee94e2dcd15039fd51e8362d588359e321e7892ad946a1efeb2` |
| Grade | `45a394cc85d20f528fbdfdea03f0f38474637abaf7da67a6c161193168fffb91` |
