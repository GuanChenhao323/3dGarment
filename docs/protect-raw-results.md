# Protecting initially satisfied requests

[Protocol](protect-raw.md) · [Scores](../reports/protect_scores.csv) · [Paired differences](../reports/protect_pairs.csv) · [Decision](../reports/protect_gate.csv)

The two readers share the generated Program drawing. Emitted comes from the model and Procedure from training declarations. Only the primary reader supplies the instructions to solve. If any primary request remains unsatisfied and a previously satisfied auxiliary request fails after [connected correction](exchange-primary-results.md), we restore selected endpoints to raw. We require both readers' initially satisfied requests to remain feasible on these drawings. This test uses no reference during selection.

All 500 images remain, including 32 rejections. The safeguard triggered on 30 drawings with Emitted primary and 11 with Procedure primary. Group and Least produced different coordinates in 17 and eight of these comparisons. There were no new geometric vetoes. All six arms had 12 cutting failures.

| Primary | Rollback | T2 | Verified | Joint | Fixed | Broken | Net | Excess removed (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Emitted | None |109|76|64|311|45|266|5554|
| Emitted | Group |110|76|64|305|19|286|5296|
| Emitted | Least |110|76|64|308|19|289|5422|
| Procedure | None |104|73|58|285|30|255|3681|
| Procedure | Group |104|73|58|284|28|256|3687|
| Procedure | Least |104|73|58|284|29|255|3766|

Fixed, broken and excess use the directed reference on 7,632 initial matches with a 3 mm allowance. Each image contributes its total, including zero for missing matches. The primary's own satisfaction stayed at 156 and 154 respectively. Verified and Joint did not change on any image in either order.

**Choice.** Both safeguards passed. Least retained 97.6% of the previous excess reduction with Emitted primary against 95.4% for Group. Least reduced the number of new violations by 26 across ten images and sacrificed three repairs across two. The mean net improvement was .046 seams per image with a paired 95% interval of [.014, .084]. Procedure saw one fewer repair and one fewer new violation.

**Primary order.** Emitted passed the registered point criteria under both safeguards. Under Least the Joint contrast was six gains and zero losses, all inherited from the unprotected comparison. Verified gained five and lost two. The net directed difference was .068 per image [−.022, .148], and additional excess removed averaged 3.31 mm per image [.59, 6.28]. IoU was .672273 against .672363 and F1 .614135 against .610480. These are exploratory image-level intervals after development on this cohort. Check dependence on repeated designs before interpreting them. Both pipelines consume the model's drawing and instructions. An independent generator comparison remains necessary.

## Reproduction

Use the private S189 archives and the original development environment. Append `--published` to each command to verify archived choices and tables.

```sh
python -B -m experiments.structure.protect_raw "$val" "$addr" "$star"
python -B -m experiments.structure.grade_protect_raw "$val" "$addr" "$refs" "$star"
```

For inference with a generated answer and a training table, see [the solver entry point and feasibility argument](protected-execution.md).
