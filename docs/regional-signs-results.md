# Can separate upper and lower choices recover the missing sewing graphs?

[Protocol](regional-signs.md) · [Generation](../experiments/structure/predict_regional_signs.py) · [Scoring](../experiments/structure/grade_regional_signs.py) · [Autonomous scores](../reports/regional_sign_scores.csv) · [Candidate coverage](../reports/regional_sign_ceiling.csv) · [Mixed choices](../reports/regional_sign_mixed.csv) · [Paired effects](../reports/regional_sign_pairs.csv)

## S421. Compatibility and coverage

We kept the two whole-drawing hypotheses from [S419](construction-mixture-results.md) and added two combinations. Upper slots use the first sign and lower slots the second, or vice versa. Each slot has a height band calculated from training examples. The top two bands form one region and the bottom two the other. We independently shuffled the partition among panel slots and among panel-pair slots for one matched control. The image evidence and weights did not change.

Splice copies the corresponding parent's decision at each slot. Resolve optimizes the new sum of local log probabilities over legal layouts. Every occupied edge requires exactly one incident stitch. The two procedures see the same local distributions and always retain both parents. We checked the saved parent plans and probabilities on every design. For the first eight images the bounded and unrestricted solvers also agreed on the objective for each mixed assignment.

On 435 of 500 images both spatial splices were legal. The remaining 65 failed in both directions. In the random partition, 204 were legal in both directions and 296 failed in both. All 722 failed proposals violated an address equation. The symmetry has a simple explanation. Complementary splices sum to the two original assignments, so their signed address residuals must cancel. Each of the two new optimizations returned a legal assignment on all 500 images for both partitions.

| Partition and method | Legal mixed plans / 1,000 | Plans using a new option | Images choosing a mixed sign | Chosen layouts different from both parents | Chosen layouts using a new option |
|---|---:|---:|---:|---:|---:|
| Height Splice |870|0|202|4|0|
| Random Splice |408|0|42|1|0|
| Height Resolve |1000|35|225|10|2|
| Random Resolve |1000|105|49|4|1|

A new option differs from both whole plans at its slot. It still belongs to the training vocabulary. A mixed sign can win even when the maximizing layout is identical to a parent, because the probability of that layout changes. The layout comparison includes all named structural choices and ignores the attached command vectors.

## Can a reference find the correct graph in the list?

The reference may choose a different candidate for each endpoint in this table. The whole list has two entries, the others at most four. Coverage gains relative to the whole list include a larger budget. The two Resolve lists have identical budgets.

| Candidates | Graph / 500 | Signed order / 500 | Full numerical / 500 | Graph / 111 new contours | Graph / 42 new graphs | Exact contour / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Both parents |358|348|131|40|7|5|
| Height Splice |358|348|131|40|7|5|
| Random Splice |358|348|131|40|7|5|
| Height Resolve |359|349|132|41|8|6|
| Random Resolve |363|354|132|43|9|6|

Height Resolve added one graph on the 42 relative to the parents. The random control covered the same eight and one more. None of these additional graph recoveries on the 42 required a new slot option within its list. Across all 500, the only extra numerical success in each Resolve list did require one. No list contained a full numerical program on any of the 42.

## Autonomous choice

Height Resolve recovered 337 graphs and 328 signed orders on 500, one more of each than Shared. It recovered six graphs on the 42 compared with five for Shared and eight for Independent. All four local policies passed the numerical test on the same 120 designs as Shared. All attempts are included.

The [decision](../reports/regional_sign_gate.csv) was negative for both training and drawing. Grouping by height made two existing choices easier to combine. The additional compatibility produced no advantage in new graph coverage over the matched random partition. We stopped this decoding intervention without retraining. Unseen structures here are combinations absent from the 10,000 training examples. The test does not measure unrestricted geometry, reference-free sewing success or drape.

## Reproduction

Start from [S419](construction-mixture-results.md#reproduction) in the same single-thread CPU environment, with its full prediction and grade archives. Run the independent first-eight generation twice before expanding. The last flag pair replays each completed study against the public tables where applicable.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
run() { local m=$1; shift; python -B -m "experiments.structure.$m" "$@"; }
for f in "" "--published" "--full" "--full --published"; do
  run predict_regional_signs "$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS" $f
done
plans=$(sha256sum "$ROOT/regional_sign_plans/all/done.json" | cut -d' ' -f1)
for f in "" "--published" "--full" "--full --published"; do
  run grade_regional_signs "$ROOT" "$PAIRED" "$REFS" "$plans" $f
done
python -B -m pytest -q -p no:cacheprovider tests/test_{regional_signs,grade_regional_signs,regional_sign_tables}.py
```

```text
regional_sign_plans  ae2659f516afbade224645648ce18d5f239189344cd770a1d952ccd29ccad1f1
regional_sign_grade  97128b2d4fa00f0b9953a7d6cb37048997fb5b4e65663f78bfc1a5e929e9f5f8
```
