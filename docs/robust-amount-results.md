# Continuous estimates did not improve whole drawings

[Protocol](robust-amount.md) · [Counts](../reports/robust_amount_counts.csv) · [Paired changes](../reports/robust_amount_pairs.csv) · [Decision](../reports/robust_amount_gate.csv)

We reused each image generator's original boundaries, stitches and discrete decisions. Program supplied its own types and donors. Geometry received its training lookup. The estimator used only the generated drawing and training bank. Independent grading started after sealing the 500 predictions per arm. Each count includes rejected and incomplete generations.

| Drawing | Amount | Changed vs Contour | Matched commands correct | All commands correct | Joint |
|---|---|---:|---:|---:|---:|
| Program | Contour | 0 | 6,585 | 72 | 68 |
| Program | Semantic | 301 | 6,588 | 71 | 66 |
| Program | Protected | 318 | 6,587 | 71 | 66 |
| Geometry | Contour | 0 | 6,698 | 75 | 71 |
| Geometry | Semantic | 309 | 6,700 | 74 | 69 |
| Geometry | Protected | 334 | 6,697 | 73 | 69 |

All six original Contour counts reproduced. Of 7,632 matched Program stitches, Semantic recovered three more than Contour in aggregate. It lost a complete instruction set and two Joint successes. Protected changed numerical requests on 318 Program and 334 Geometry drawings. It recovered no new Joint case against either control. On both sources Semantic and Protected passed exactly the same drawings, each losing two versus Contour.

Only initially complete drawings with all commands independently recovered can pass Joint. We solved only those cases using the same original local projection and Tight refinement. All attempted solves returned, and the original evaluator rechecked correspondence, independent requirements and compliance with the model's own commands. This pruning does not estimate T2, Verified or fidelity over the whole population.

We [recomputed the residuals](../experiments/structure/audit_robust_losses.py) on every lost Contour success. For each generator, both continuous estimators lost one case to instruction error and another to reference length after successful instruction recovery. In all four drawing comparisons the failing residual exceeded 3 mm by more than 0.01 mm. This rules out threshold round-off as an explanation for the observed losses. The semantic and protected interval calculations also passed an independent grid comparison on 80 synthetic queries.

Stop this estimator under the registered criterion. The conditional transfer bound only protects a specified training label when the tightened residual is attained. The true label can differ. We retain Contour plus Tight as a development control. Neither estimator enters the reserved test.

## Replay

Use the original server inputs with the commands below. The third prediction argument points to the sealed training bank's parent directory. Verify existing predictions and grades with `--published`. The audit reads both archives without writing case data.

```sh
python -B -m experiments.structure.robust_amount "$val" "$addr" "$q/conditional_amounts" "$star"
python -B -m experiments.structure.grade_robust_amount "$val" "$addr" "$refs" "$star"
python -B -m experiments.structure.audit_robust_losses "$val" "$addr" "$refs" "$star"
```

| Stage | Code | First eight | All |
|---|---|---|---|
| Prediction | 8eadb300 | `750da5a54a23f62101f8db481f618525dc16c935e9982204f5418abb61e98aed` | `d819aecfe8d1d640a9cac2dcc5b50a08fd4a7815c00532c3cd837f8d93028c4c` |
| Scoring | 8276731f | `bf5bd95abd665f32621882d089078ab52eb3a3c23e4221bdf35defa45551753a` | `bc7f99b7bfc598ee093ee7a8bcdd20a5a66c0e96f1c7872b620d7a9df59cd118` |
