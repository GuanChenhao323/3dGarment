# Does a recovered ease allowance support an edit?

A pair of equal-length curves can satisfy many different ease caps. To expose those differences, ask the drawing to use the full permitted allowance. This is a numerical stress test on generated sewing lines. Real cutting, fabric response and fit require separate tests.

## Development plan before editing

Use all 388 Geometry adapter outputs from [the amount study](draft-edge-transfer.md). Freeze the Mixed projected drawing as a common parent. No second edit budget enters the original T2 comparison. In canonical unordered stitch address order, choose the first stitch called ease by **any** of Reader, Mixed or Procedure. This choice uses no reference information. Record missing or invalid parents and missing targets. Reader includes the lookup fallback on unsupported names.

For a predicted ease cap c, temporarily impose donor length D = (1+c) R, with R the receiver length. Keep all other instructions from the common parent. The solver's existing ratio equation implements this point constraint. The persistent seam stays ease, including in DXF export. A policy that has no ease at that address abstains. Repeat uses the original unmodified parent instructions in the same solver. Retain an unmoved parent control. All solves have a new 10 mm L1 budget per vertex from the same parent. Preserve all outcomes including inability to reach a requested ratio.

Primary comparison on the shared set of selected addresses independently matched to reference ease is Mixed versus Reader for reaching the reference upper boundary within 3 mm in receiver units, with the correct predicted donor. Compare Procedure separately. For Parent and Repeat score actual lengths without requiring an emitted direction. Check how often a policy reaches its own target and misses the independent one. Count newly broken and repaired nontarget matched seams at fixed addresses. Whole-design success additionally requires complete initial correspondence, a clean cutting check and compliance of all other pairs. Report selection and coverage on all 388. This is a conditional edit diagnostic. It does not replace the independent post-solve rematching trial.

For downstream tracing, follow every Geometry case where Mixed alone beats at least one of the fallback reader and procedure table in *full instruction recovery* before execution. These nine cases are selected retrospectively. Trace parent, repeat and all applicable edits through DXF readback and 25 mm mesh sampling. For CPU XPBD, take the first case by original rank in each of three disjoint groups (gain over Reader only, over Procedure only and over both). Keep missing or failed outputs. Compare parent, Mixed edit and corresponding reference using the same assembly setup. The mesh comes directly from the pattern. DXF readback is a separate check.

## Results on the fixed common parent

Out of 388 designs, 19 generations failed, 178 had no predicted ease in any policy, and 191 supplied a target. Only 93 selected stitches matched a reference pair. In 56 the reference specified ease, including 33 designs with complete correspondence. Forty of the 56 original lengths already met the reference upper boundary. We therefore also report the 16 that needed a change.

| Policy | Reached / 56 | Reached from outside / 16 | Whole / 56 | Whole from outside / 16 |
|---|---:|---:|---:|---:|
| Unmoved parent | 40 | 0 | 14 | 0 |
| Repeat | 39 | 0 | 16 | 0 |
| Reader | 40 | 3 | 15 | 1 |
| Mixed | 44 | 4 | 17 | 1 |
| Procedure | 45 | 5 | 18 | 2 |

Mixed gained four targets and lost none against Reader (paired exact p = .125), but gained only one of the 16 initially outside tolerance relative to Reader. It lost one target to Procedure without a gain. Eight Mixed edits satisfied their own point request while missing the independent upper boundary or its direction. Of the 56, one had no Mixed ease at the selected address. On the other seams, Mixed repaired ten and broke two in these designs. None of these counts establish improved general editing ability. Target choice is symmetric across predicted labels, but the parent was projected under Mixed.

[Counts](../reports/draft_ease_scores.csv) · [Paired changes](../reports/draft_ease_pairs.csv)

## Export on nine full-recovery gains

Six drawings gained against Reader only, two against Procedure only and one against both. The first union target was a reference ease on six. Reader and Mixed each abstained on three, leaving 39 available outputs across the five policies. All passed the DXF and mesh structure checks. Direct DXF layer readback and the 25 mm rest mesh introduced zero new 3 mm violations and removed zero. This preserves errors as well as successes. For example, the six Mixed edits contained four ordinary seam violations in total on the original correspondence at all three stages. Five met the independent upper boundary and all other seam tolerances, the same count as Repeat. The nine cases were selected on improved label recovery, so these are conditional results.

[Curves, exported sewing lines and rest mesh](../reports/draft_ease_export_scores.csv)

## Reproduction

Use the [draft transfer roots](draft-edge-transfer.md). Keep all DXF files and numerical trajectories under the server's private run directory.

```bash
twice() {
    python "$@" --first
    python "$@"
}
twice scripts/activate_draft_ease.py "$validation" "$head"
twice scripts/score_activated_ease.py "$validation" "$refs" "$lookup" "$head"
twice scripts/trace_draft_ease.py "$validation" "$refs" "$lookup" "$head"
twice scripts/trace_draft_ease.py "$validation" "$refs" "$lookup" "$head" --xpbd
```
