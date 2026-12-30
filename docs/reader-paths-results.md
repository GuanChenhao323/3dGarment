# S380–381. Which controls reproduce the apparent instruction gain?

[Two paths](reader-paths.md) · [Four-policy design](paired-reader-profiles.md) · [Paired estimates](../reports/development_reader_paths.csv) · [Pass profiles](../reports/reader_profiles.csv) · [Label changes](../reports/label_changes.csv) · [Group sensitivity](../reports/reader_groups.csv)

## Paired development evidence

On the same 500 attempts by the Program image model, identical generated drawings receive four competing policies. Equal makes every seam a plain join. Length and Procedure use [identical training examples and voting](instruction-capacity.md). They differ only in whether the labels were inferred from training curves or recorded by the drafting program. Emitted executes the image model's instructions. Verification checks the original reference, cutting and correspondence. Neither the model's label nor a self-compliance check determines the target. All 32 rejections and 11 additional drawings without matches stay in the denominator.

| Emitted minus control | Verified gains / losses | Change in percentage points | 95% by design | By contour | By sewn order |
|---|---:|---:|---:|---:|---:|
| Length |15 / 1|+2.8|[+1.0, +4.6]|[+0.80, +5.35]|[+0.42, +6.04]|
| Procedure |5 / 2|+0.6|[−0.4, +1.6]|[−0.42, +2.00]|[−0.39, +2.06]|
| Equal |20 / 3|+3.4|[+1.6, +5.4]|[−0.44, +8.75]|[−0.21, +8.91]|

Among the 15 designs verified by Emitted and missed by Length, ten also passed under **both Equal and Procedure**. Five failed all three alternatives. The only loss to Length passed Procedure too. Relative to Length on these same drawings, Emitted's mean panel IoU was lower by .000760 [−.001422, −.000114] and stitch F1 was higher by .002901 [−.001718, +.007646]. Joint gained 20 and lost none. Joint includes instruction recovery, so that result does not establish a geometric gain of twenty.

## Changing the labels while holding the reader fixed

Switching the training table from measured to declared labels gained 11 verifications and lost none on Program drawings (+2.2 points). Six of 325 contour groups had positive net changes, none negative. Omitting any one group left at least seven net gains. Under the 262 sewn-order groups the corresponding minimum was five. This contrast has positive intervals under both schemes, [+0.42, +4.61] and [+0.21, +5.24] points.

On Geometry drawings, the same switch gained 12 and lost two (+2.0 points). Ten of the 12 gains occurred on images that also improved under the same label switch on Program drawings. The grouped intervals were [0.00, +4.56] and [−0.43, +5.32] points. On Geometry, Procedure versus Equal gained 18 and lost seven. Removing one contour can erase this net gain. Accordingly, the evidence for label source is strongest on Program drawings. Comparing Emitted with Geometry Procedure leaves 15 verifications unique to each. The decoder's independent advantage remains unresolved.

## Two ways to reach the T2 endpoint

The endpoint replay recovered the original 37 gains and nine losses against raw Geometry on development images (two-sided exact McNemar p = 0.00004056). It checked the discordant counts with the direct binomial sum. This is a rehearsal on 500 images. The proposed primary analysis requires the separate [reserved 2,000 pairs](reserved-e1.md).

| Change | Switch drawing first | Switch drawing after Procedure | Mean of the two paths |
|---|---:|---:|---:|
| Geometry drawing to Program drawing |+0.6|−1.0|−0.2|
| Raw to Equal |+2.6|+4.4|+3.5|
| Equal to Length |−1.4|−2.2|−1.8|
| Length to Procedure |+3.0|+3.6|+3.3|
| Procedure to Emitted on Program |+0.8|+0.8|+0.8|
| Total (percentage points) |+5.6|+5.6|+5.6|

Every image follows both paths. The first path goes through raw Program. The second switches generators under Procedure. The contribution assigned to the drawing changes sign. Neither path isolates what retraining the backbone caused. Both end in an F1 decline of .023819 [−.046183, −.002023] from raw Geometry. For Verified and Joint, the decomposition begins at Geometry Equal because the primary raw archive lacks those fields. Its starting point must not be confused with raw Geometry. All intervals are descriptive and unadjusted.

## Reproduction

Run from the research checkout, on the server, with the [paired development archives](paired8-results.md#reproduction), [frozen reference groups](grouped-generation.md) and a private study root. Only the aggregate tables leave the server. The 142 rows include paths, signed path differences, two-order averages, endpoint totals and direct comparisons. Changes and interval bounds are in millionths. Divide by 10,000 for percentage points. Higher and lower count the signs of paired changes, including changes of continuous outcomes.

```bash
export PYTHONPATH="$PWD:$PWD/scripts" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in "" "--published"; do
    python -B -m experiments.structure.audit_reader_paths "$Validation" "$star/reader_paths" --validation-controls "$Lookup" $mode
    python -B -m experiments.structure.paired_reader_profiles "$Lookup" "$star" $mode
done
python -B -m pytest -p no:cacheprovider -q -o tmp_path_retention_policy=none tests/test_paired_endpoint.py tests/test_reader_paths.py tests/test_reader_seals.py tests/test_reader_path_tables.py tests/test_paired_reader_profiles_tables.py
```

Receipts e5373aa4 and d0371c16 replayed exactly. The release reader requires the terminal harvest digest, frozen plan, decoder and score seals, controls and sensitivity breakdown. A synthetic test completed the 2,000-case all-failure path and detected a changed final control file. It provides no evidence about reserved outcomes. Only after actual completion, use a separate destination and supply the final digest instead of a development control path.

```bash
python -B -m experiments.structure.audit_reader_paths "$Study/reserved_e1" "$Study/released_paths" --release "$HarvestDigest"
```
