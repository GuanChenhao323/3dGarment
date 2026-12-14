# What can be recovered from a generated stitch list?

This analysis follows the first eight images in the [paired 8B development protocol](paired-validation.md). Both adapters were trained on the same 10,000 designs for 314 updates. The original 56 policy scores are sealed. We replayed every row. All eight inputs remain in each denominator. The first batch helped design this analysis. No population claim follows from this small sample.

## An incomplete response can still contain a full boundary

Each generator finished six streams. The other two responses in each arm reached the next stitch with fewer than two unused addresses. The header had committed to more stitches than the panels could support. The rejected streams count as failures in the original evaluation. The program generator emits instructions last, so these prefixes do not supply instructions.

[Recovery](../scripts/close_exhausted_prefix.py) keeps all panels and the original order of completed joins. Capacity stops after the final complete join. Vote sorts the number of edges per panel in descending order and uses the nearest training profiles by zero-padded L1 distance. Each nearest training design votes for a seam count, with ties resolved toward the smaller count. Vote keeps at most that many joins. Both alternatives correct only the count and close the list. Accepted original outputs remain untouched. Results below are for unprojected geometry.

| Source | Stop policy | Parsed | Matched seams out of 258 | Complete drawings | Mean panel IoU | Mean stitch F1 |
|---|---|---:|---:|---:|---:|---:|
| Geometry | Original | 6 | 104 | 1 | .517 | .453 |
| Geometry | Capacity | 8 | 136 | 1 | .666 | .546 |
| Geometry | Vote | 8 | 133 | 1 | .666 | .547 |
| Program | Original | 6 | 101 | 1 | .511 | .371 |
| Program | Capacity | 8 | 135 | 1 | .669 | .469 |
| Program | Vote | 8 | 131 | 1 | .669 | .468 |

The [scores](../reports/exhausted_prefix_first.csv) and [paired changes](../reports/exhausted_prefix_first_pairs.csv) show gains from retaining geometry that had scored zero. Every raw T2 count was zero. Equality on the original geometry arm passed T2 once with incomplete matching. The original predicted program passed T2 zero times. No arm passed strict T2.

The [prefix check](../scripts/grade_exhausted_prefix.py) asks if *any* stopping position suffices. Matching uses only panel shapes and edge geometry. A shorter list therefore cannot change the correspondence of a retained stitch. A complete result requires exactly as many stitches as the reference and a reference match at every one of those positions. Only one drawing in each arm passes this test, the same input already complete in both. This bound applies to the emitted lists here and does not constrain a decoder that can replace a pairing.

## A complete drawing can still encode an unattainable request

The single shared design has 26 seams. The program recovered the types of all ten gathers and the correct donor for each but predicted 2.0 everywhere. The reference uses about 1.37. All ten miss the independent 3 mm amount criterion. We distinguish three tests.

1. **Fixed reference.** With a 10 mm L1 budget per vertex, fixed world-space Bézier controls and pinned arc endpoints, the maximum directed reference residual has a lower bound of 12.19 mm on the geometry drawing and 4.06 mm on the program drawing. An individual seam suffices to exclude the first. The second needs the [shared endpoint relaxation](shared-endpoint-bounds.md). A separate bounded solver allowing curve scaling left four and eight violations, respectively. Those counts describe that solver alone.
2. **Allow errors in the instruction.** For reference ratio t and reference receiver length R, allow each gather its own r satisfying R |r/t − 1| ≤ 3 mm and r ≥ 1.1. Fix types, directions and other instructions. Even this relaxation leaves a lower bound of 8.58 mm on the geometry drawing. The program drawing remains unresolved under these wider bounds.
3. **Solve the generated instruction.** We found coordinates satisfying the program's own 2.0 requests and all its other instructions. Maximum directed error was 0.377 mm under the predicted instructions and 57.602 mm under the fixed reference. Independent rematching preserved all correspondences, stitch F1 was 1, panel IoU was .776 and T1 did not fail. All ten reference gathers exceeded tolerance and T2 failed. This is a diagnostic coordinate witness. It does not replace the primary solver output.

![Excluded ratio intervals and measured solutions for the two drawings](../paper/gather_bands_first.svg)

### How the interval test works

For donor length D, receiver length B and a candidate ratio in [l, h], any solution with error at most e satisfies D/h − B ≤ e and B − D/l ≤ e. For an unbounded upper endpoint use zero for 1/h. The [interval solver](../scripts/gather_band_bound.py) replaces only these two coefficients for each gather. A separate ratio is allowed on each edge inside a bin. Any common ratio is included in this relaxation. We exclude an entire bin only when a recomputed dual lower bound exceeds 3.00001 mm. All comparisons use the evaluator's numerical length convention.

The [sweep](../scripts/audit_gather_bands.py) covers 38 bins of width .05 from 1.1 to 3, then [3, ∞). We test one fixed value at each remaining midpoint and 3 in the tail. The [replay](../scripts/replay_gather_bands.py) rechecks the saved multipliers and actual nonlinear residuals. Of 39 bins per drawing, 31 and 23 were excluded. Six and fifteen probes yielded coordinates. These 21 witnesses all failed the original directed reference check. A bin without a witness may still contain a solution. The witnesses only establish seam feasibility in the specified motion domain.

See the [summary](../reports/gather_bands_first.csv), [intervals](../reports/gather_bands_first_grid.csv), [coordinate replay](../reports/gather_witness_first.csv) and [figure source](../scripts/plot_gather_bands.py). Replay fields count events or sum measurements. The measured program fields apply to the one program witness. The geometry arm has no predicted program. Zero in an inapplicable field contributes nothing to a total.

## Replay

Use the original private study, fit, validation and reference paths. Set D, G, B and W to fresh directories under the server home. The checks require the original first grade. The final driver waits for the original full validation and uses no GPU.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in small first; do
    "$PY" -B scripts/close_exhausted_prefix.py "$Study" "$Fits" "$Validation" "$D" "$stage"
done
"$PY" -B scripts/grade_exhausted_prefix.py "$Study" "$Validation" "$D" "$REF" "$G" --first
"$PY" -B scripts/audit_gather_bands.py "$Study" "$Validation" "$G" "$REF" "$B" --first
"$PY" -B scripts/replay_gather_bands.py "$Study" "$Validation" "$G" "$B" "$REF" "$W" --first
bash scripts/run_prefix_recovery.sh "$PY" "$Study" "$Fits" "$Validation" "$REF" "$D" "$G" "$B" "$W" "$(git rev-parse HEAD)"
```

The full run reuses the first eight. The interval analysis includes original complete matches with at least two reference gathers sharing one common ratio across all gathers. Eligibility uses independent labels only during scoring. All design-level evidence remains on the server.
