# S425 · Can a single generated drawing support whole-program retrieval?

[Protocol](program-vote.md) · [Scores and strata](../reports/program_vote_scores.csv) · [Paired changes](../reports/program_vote_pairs.csv) · [Action diversity](../reports/program_vote_support.csv) · [Candidate limits](program-availability-results.md)

A Geometry adapter drew the panels and chose stitch partners once for each development image. We kept those raw drawings fixed throughout the reader comparison. We searched a private training index of 10,000 designs with 301,662 stitches. The retrieval key contains generated panel names, their boundary edge counts, stitch addresses and flips. At most 32 neighbors with the same key were ranked by their pre-solve arc lengths. The reader reuses commands and retains the generated outlines. The local solver can move each vertex by at most 10 mm.

For each candidate and training neighbor, count the commands that agree in type, side and amount under a 3 mm tolerance using the neighbor's receiver. Marginal chooses one command at a time. Sum chooses a complete candidate with the highest total number of agreements. Whole first counts neighbors on which the entire vector agrees and breaks ties with Sum. A missing key uses the original Procedure lookup. The stronger reader therefore requires additional training storage and CPU work but no second image decode.

| Reader | T2 | Strict | Verified | Joint | All requests | Correct stitches | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Procedure |109|81|76|63|70|6,673|.680168|.626655|
| Marginal |109|80|76|69|78|6,718|.680060|.626541|
| Sum |110|81|77|70|79|6,712|.680064|.626298|
| Whole |110|81|77|70|80|6,710|.680075|.625798|
| Program on its own drawing |108|78|76|64|67|6,557|.671157|.610480|

## What changed?

The primary Whole versus Marginal comparison added one Joint pass and lost none. Sum and Whole chose distinct commands on 22 images and agreed on every Joint outcome. On the same candidate set, changing the objective added one full instruction recovery and no verification gain. The prespecified screen for retaining Whole passed, but the specific effect of optimizing complete agreement is weak.

Against Procedure, Whole added seven Joint passes with no losses on 500 development attempts. The seven gains span six target contour groups. The unadjusted two-sided sign probabilities are .015625 per image and .03125 per nonzero group, with no negative group represented in the bootstrap sample. Six of the seven net gains were already achieved in aggregate by Marginal. Whole gained three verified designs and lost two. The effect on T2 was two gains and one loss. Both mean fidelity measures dipped slightly. Whole repaired 270 initially failing requests but introduced 74 errors, versus 259 and 68 for Procedure.

Program on its own drawing passed Joint on 64. Against this different drawing, Whole gained 13 and lost seven with a 95% contour interval of −0.63 to +3.07 percentage points. This strengthens the one-pass control for future work. It does not establish superiority over joint generation.

## Coverage

There were 26 generation rejections and 258 accepted drawings with no exact training key. Only six accepted drawings had a single training match. Of the 210 with multiple training matches, 133 had at least two distinct label vectors among the retrieved candidates. Marginal and Whole differed on 78. All 141 complete initial correspondences were on supported drawings. These results say nothing about the ability of the reader to improve the generated partner graph. The [target audit](program-availability-results.md) tests that limitation directly.

## Reproduction

Use the private development archives in [the independent transfer study](parallel-commands-results.md). VAL refers to the 8B validation directory, ADR to the address archive, ROOT to the private structure study directory and REFS to the original independent reference file. The training bank uses the training manifest next to VAL. The [availability check](program-availability-results.md) additionally requires the original contour group records. Keep all individual records on the research server.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m experiments.structure.program_vote "$ROOT" "$VAL" "$ADR" --train
python -B -m experiments.structure.program_vote "$ROOT" "$VAL" "$ADR" --train --full
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.program_vote "$ROOT" "$VAL" "$ADR" $f
done
for m in grade_program_vote program_availability; do
  for f in "" "--published" "--full" "--full --published"; do
    python -B -m experiments.structure.$m "$ROOT" "$VAL" "$ADR" "$REFS" $f
  done
done
python -B -m pytest -q -p no:cacheprovider tests/test_program_{vote,vote_tables,availability_tables}.py
```

SHA-256 of private completion manifests

```text
program_vote_bank      6cb4a3826bc7ea8f443cb3375ba3abbc338fccd42f584ba7253c8364c756aa93
program_vote           7df634a337408bdde37480ca56547a369da4b4c9a3de1bf237be151a87e073e6
grade_program_vote     b480be85eea81454e54cd1e5357a233a239ee6feaa6e698072068823dae462a7
program_availability   2d09127cb12e6e3d7e962cdb5f27f5406a5020a57fdb11fce562e5bcaed95de1
```
