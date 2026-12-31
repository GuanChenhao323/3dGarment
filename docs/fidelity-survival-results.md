# When do more T2 passes also preserve the design?

[Plan](fidelity-survival.md) · [Threshold algorithm](../experiments/structure/fidelity_survival.py) · [Archive checks](../experiments/structure/audit_fidelity_survival.py) · [All extrema and areas](../reports/fidelity_survival.csv) · [Displayed counts](../reports/fidelity_grid.csv) · [Grouped intervals](../reports/fidelity_intervals.csv)

## S422. Require the same design to satisfy all three conditions

The [two free-form 8B adapters](paired8-results.md) generated their own boundaries and stitch pairs from the same 500 development images. Program Emitted gained 28 T2 passes over raw Geometry but had lower average IoU and F1. Comparing the three separate averages cannot tell us which designs meet all three requirements.

Here a design counts if its T2 decision passes, its final panel IoU reaches a specified value and its final stitch F1 reaches another. Both comparisons are inclusive. Rejections and missing matches stay in the denominator. Both Procedure controls use the training lookup at the generated addresses. Program Procedure and Program Equal start with exactly the same initial drawing as Emitted. Geometry uses a separate adapter. These comparisons are retrospective. None alters the registered test.

![Net T2 pass differences at joint IoU and F1 thresholds](../paper/fidelity_survival.svg)

| Both thresholds | Emitted | Raw Geometry | Geometry Procedure | Program Procedure | Gains / losses against raw |
|---|---:|---:|---:|---:|---:|
| 0 |108|80|109|104|37 / 9|
| 0.5 |98|73|99|94|35 / 10|
| 0.7 |84|62|85|79|34 / 12|
| 0.8 |67|47|64|64|27 / 7|
| 0.9 |31|18|25|29|18 / 5|
| 1 |3|3|3|3|0 / 0|

Relative to raw Geometry, Emitted leads on 94.51% of the threshold square, trails on 2.32% and ties on 3.17%. The minimum margin is −3. A post hoc example is IoU at least 0.96 and no minimum F1, where Emitted has five passes and raw Geometry eight. The exact minimum is also attained at 0.959652. This reversal falls between displayed grid points. A fraction of threshold area measures sensitivity to a choice of thresholds. It does not estimate the fraction of garments that improve.

The end-to-end comparison against Geometry Procedure ranges from −9 to +11. Emitted leads on 17.55% and trails on 70.82% of the threshold square. On Program drawings alone, Emitted has at least as many T2 passes as Procedure at every pair of thresholds. It leads on 93.02% of the square. This is a statement about counts. At zero thresholds seven designs improve and three regress. It does not guarantee improvement for a particular design.

## An integral cross-check

Let $Z$ indicate passage and $u,v$ denote a design's IoU and stitch F1. Its contribution to the pass count at thresholds $a,b$ is $Z[ u\ge a ][ v\ge b ]$. The integral of this indicator over the unit square is $Zuv$. For each contrast we compare two calculations.

1. Collect all distinct passing scores on each axis and add zero and one. A point exactly at a score still passes. On each interval open at its lower end and closed at its upper end, evaluate the count at the upper end by a cumulative histogram. Retain zero separately for extrema. Multiply the difference in each cell by its exact area.
2. Sum the paired differences in $Zuv$ directly. Both calculations use signed 64-bit integers on the archived millionth scale. The area denominator is $10^{12}$. The two sums must match exactly for every contrast.

Below we divide by 500 and express the integrated differences in percentage points. The 95% intervals use 10,000 paired resamples of 325 target contour groups with seed 1212. They describe integrated differences under uniform threshold weighting. They are neither simultaneous confidence bands for the surface nor evidence on reserved inputs.

| Emitted minus control | Criterion | Difference | 95% interval |
|---|---|---:|---:|
| Raw Geometry | T2 |+4.10|+1.53 to +6.98|
| Raw Geometry | Strict |+2.55|−0.02 to +5.45|
| Geometry Equal | T2 |+1.66|−2.41 to +6.76|
| Geometry Procedure | T2 |−0.17|−2.22 to +1.84|
| Geometry Procedure | Verified |+0.06|−1.81 to +1.96|
| Geometry Procedure | Joint |+0.24|−1.22 to +1.67|
| Program Procedure | T2 |+0.64|−0.37 to +1.99|
| Program Procedure | Verified |+0.52|−0.39 to +1.79|
| Program Procedure | Joint |+1.08|+0.19 to +2.14|

For T2 versus raw Geometry, 37 gains contribute +5.58 points, nine losses −1.36 and 71 common passes −0.12. The other 383 contribute zero. Strict also requires a complete initial map. Verified checks the rematched drawing, and Joint additionally checks the command list and compliance with its own requests. For the latter two outcomes we use the stricter lookup-study definitions. Overall, evidence of a gain over raw drawings survives uniform weighting. The same analysis leaves a small uncertain difference from a training lookup on independent drawings. We retain the lookup control.

## Reproduction

Use the private [S419 archive](construction-mixture-results.md#reproduction) for the frozen contour labels, and the [8B validation, address and reference paths](occupancy-distance-results.md#reproduction). Only the contour group and rank come from the planner archive. Its outputs play no part in these pass decisions. The 8B manifest records the source manifest digest. The test checks the common split, identical geometry and program validation files, reference digest, image paths, garment and design identifiers and archived grade hashes. The two backbones have different training configurations.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.audit_fidelity_survival "$ROOT" "$VAL" "$ADR" "$REFS" "$PAIRED" $f
done
python -B paper/plot_fidelity_survival.py
python -B -m pytest -q -p no:cacheprovider tests/test_fidelity_{survival,tables,plot}.py
```

```text
fidelity_survival  9f240316724a91c914c087e3ed9015a04aad39070b07f83f1fe20c34dc9c6d3a
```
