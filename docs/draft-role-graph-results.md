# S437. Which seams benefit from geometry?

The [registered comparison](draft-role-graph.md) retains Height. Reading raw generated edges helped select among existing bundles. The comparison gives no evidence that messages along a panel account for this gain. The [projection study](draft-role-projection.md) checks whether it survives execution.

## Whole-design results

One image produced a drawing and a stitch list. Each row used the same 500 outputs. A signed match preserves the oriented sewing sequence up to the allowed cyclic correspondence. An exact match additionally requires the discrete boundary. There were 323 signed and 195 exact matches before checking any instructions. Every subsequent column requires all corresponding stitches to pass together.

| Reader | Type | With donor | With amount | Exact with donor | Exact with amount |
|---|---:|---:|---:|---:|---:|
| Height | 211 | 201 | 119 | 129 | 78 |
| Measured on the raw drawing | 0 | 0 | 0 | 0 | 0 |
| Pair | 197 | 179 | 106 | 116 | 72 |
| Proxy | 112 | 105 | 64 | 67 | 42 |
| Graph | 210 | 194 | 109 | 126 | 74 |
| Height + Pair | 227 | 217 | 120 | 137 | 78 |
| Height + Proxy | 226 | 214 | 118 | 135 | 77 |
| Height + Graph | 227 | 217 | 120 | 137 | 78 |

The direct measurement rule disagreed with the reference type counts on every signed match. Graph alone recovered 89 more complete directed assignments than Proxy, trained with measured labels on the same training pairs. It still trailed Height by seven. The geometry readers use two shared updates on directed stitch endpoints. Pair keeps the same parameter count and uses the node itself for both neighbor inputs. Each fit used 11,302 parameters, seed 437 and ten epochs over 10,000 training designs with 301,662 seams. Training coordinates were predicted in sample with the training structures supplied. Development structures, pairings and coordinates were generated without these inputs.

Fusion adds the mean log probability of the proposed seam labels to the Height score for each candidate bundle. The selected label uses its training median. The standalone regressors play no role in fusion. This distinction matters because the fused predictions still rely on the original inventory of named bundles.

Against Height, Graph fusion gained 21 directed assignments and lost five (+3.20 percentage points, 95% paired interval +1.35 to +5.23 across 325 contour groups). It gained one numerical program and lost none (+0.20 points, interval 0 to +0.66). Against Pair fusion the directed wins and losses were two each. Against Proxy fusion they were six and three (interval −0.60 to +1.77 points). Neither Graph arm met the [selection rule](../reports/draft_roles_gate.csv). Repeated use of these development images and a single training seed limit the interpretation of the intervals.

On 42 unfamiliar graphs the same six signed matches remained. Height missed the type counts on all six. Each fused reader recovered two complete directed assignments, one of which also had an exact boundary. None recovered a numerical program. The labels helped on some already matched structures and left the 36 missing signed structures unresolved.

[Counts](../reports/draft_roles_scores.csv) · [Paired changes](../reports/draft_roles_pairs.csv) · [Intervals](../reports/draft_roles_intervals.csv)

## Reproduction

Use the [Height drawings](height-drawings-results.md), the same training features and regional decoder, and the private development archive from [S436](receiver-joint-choice-results.md#reproduction). ROOT denotes the conditional archive. RECEIVER and VECTORS point to the parent directories of the full training receipts. Only the last stage takes evaluation references. Each loop checks the pilot, replays it, runs the inclusive split and replays that split.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
run_stage() {
  for f in "" "--published" "--full" "--full --published"; do
    python -B -m "$@" $f || return 1
  done
}
run_stage experiments.structure.draft_role_graphs "$FT" "$DATA" "$SERIAL" "$PLAIN" "$RELATIONS" "$RECEIVER/full" "$VECTORS/full" "$ROOT"
run_stage experiments.structure.fit_draft_roles "$ROOT"
run_stage experiments.structure.predict_draft_roles "$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS"
run_stage experiments.structure.grade_draft_roles "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -p no:cacheprovider -q tests/test_fit_draft_roles.py tests/test_predict_draft_roles.py tests/test_draft_roles_tables.py
```

| Stage | Revision | Full receipt SHA-256 |
|---|---|---|
| Graphs | 3aae7b65 | `3061319027693284afd1454c60d73de3dd9f23b4535c9d225b67e98ab01bb201` |
| Fitting | 34b38df2 | `d67ae20dff28565d5eac39e3bdce3b2818f1f32f4c1e2f3091dc0bc79c1afdb5` |
| Predictions | 3923cb13 | `06282ec95bef931a8baa18896867cc4443b24201cbb8930502b73f5e3be10a77` |
| Scoring | dec23c01 | `a49a5d7decb0f50cee471781166b7f9c7f47d393d5242e65a587dead36062c23` |
