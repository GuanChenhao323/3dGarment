# Conditional visual seam study

This development experiment asks whether a render helps predict the partner of a given edge. A second experiment applies the learned relation heads to an existing image generator's actual outputs. Neither uses the reserved 2,000-image cohort.

## Inputs and information boundaries

Use the paired training manifest from the full stitch-program experiment. It must bind the geometry and program targets for the same 10,000 training and 500 validation designs. Features use one original camera view per input. The descriptors pool grayscale darkness, contrast and eight unsigned gradient bins over 12 by 12 cells. The feature script serially processes one render at a time and reuses verified blocks. All outputs below belong in a new directory in the researcher's home. Keep descriptors, weights, prediction traces and row-level results on the server.

The conditional task receives names, indices, boundary sizes, flip and the first edge's length and curve kind, in addition to the selected image condition. Partner coordinates and reference declarations are labels. Same-panel stitches do not enter this task. Every predicted length is graded against the target length and the independent directed declaration. Joint success requires both errors to be at most 3 mm.

The archive experiment reads an existing 453-image pilot. It verifies design separation and reuses the original camera rather than selecting the reference camera. It predicts from the generated structure and earlier edge in canonical name order. Same-panel stitches use the same equality fallback across all four learned arms. Averaging across seeds operates on the class logits and log-parameters before decoding one program. Only the scoring process transfers reference declarations. Original image outputs, geometric correspondence and the solver's per-vertex 10 mm L1 budget are fixed across treatments.

## Reproduction

Use the repository root and its research environment. Set `ROOT` to the existing experiment root, `PAIR` to the full paired directory, `AUDIT` to the archived correspondence directory and `OUT` to a fresh destination under home. The script names below use the python interpreter in the activated environment.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
f="$OUT/features"
t="$OUT/fits"
s="$OUT/scores"
a="$OUT/archive"
python -B scripts/mate_image_features.py "$PAIR" "$f" --pilot
python -B scripts/fit_visual_mates.py "$PAIR" "$f" "$t/pilot" --pilot
python -B scripts/score_visual_mates.py "$t/pilot" "$PAIR" "$s/pilot"
python -B scripts/summarize_visual_mates.py "$t" "$s" "$OUT/pilot" --pilot
python -B scripts/infer_visual_archive.py "$ROOT" "$PAIR" "$f" "$t" "$a/cache" "$a/pilot" --pilot
python -B scripts/score_visual_archive.py "$ROOT" "$AUDIT" "$a/pilot" "$a/pilot_scores" --pilot
python -B scripts/summarize_visual_archive.py "$a/pilot_scores" "$a/pilot_summary" --pilot
python -B scripts/mate_image_features.py "$PAIR" "$f"
for seed in 1212 1213 1214
do
  python -B scripts/fit_visual_mates.py "$PAIR" "$f" "$t/$seed" --seed "$seed"
  python -B scripts/score_visual_mates.py "$t/$seed" "$PAIR" "$s/$seed"
done
python -B scripts/summarize_visual_mates.py "$t" "$s" "$OUT/validation"
python -B scripts/infer_visual_archive.py "$ROOT" "$PAIR" "$f" "$t" "$a/cache" "$a/all"
python -B scripts/score_visual_archive.py "$ROOT" "$AUDIT" "$a/all" "$a/scores"
python -B scripts/summarize_visual_archive.py "$a/scores" "$a/summary"
```

## Reading the tables

The geometry arm constructs five labels from the observed training lengths. Differences up to 1 mm give the equality class. Larger differences are split by direction and a length ratio threshold of 1.10. The program arm uses the declared class, direction and amount. Both fit the same architecture with cross-entropy for category, a class-specific signed log-ratio forecast and a class-specific log parameter. For the geometry arm the scalar parameter is the absolute log length ratio. For the program arm it is the log gather factor or log of one plus the ease bound. The image branch sees zeros in blind training and evaluation. The shift condition rotates the validation descriptors by one design at inference, without refitting.

The prior is the raw length forecast. Project clips it to the interval specified by the model's own rule. Factor replaces only the amount for correctly directed classes. Oracle projects the same prior onto the entire measured reference declaration. The latter two are diagnostic. Class accuracy includes side. Gather precision and recall use correctly directed gathers as the numerator. The absolute parameter error sums use only correctly directed gathers. Fix and harm count changes in joint success from prior to project and repeat across stages. Avoid summing them over stages.

Design-level effects average seeds within design before resampling 10,000 times with seed 1212. The reported intervals describe design sampling conditional on these three fits. The seed columns show training variation. Ppm denotes probability differences multiplied by one million. Divide by 10,000 to read percentage points. The unseen subset means unseen exact cyclic topology in this particular training inventory. It does not establish coverage beyond a procedural component library.

## Re-estimation after both edges have been drawn

This exploratory ablation changes only the numerical factor of a predicted gather. It reuses the full image program ensemble even for the 14-design engineering check. The check fits links to 128 training records. The full fit uses all 10,000. Run the following after the archive commands above.

```bash
b="$OUT/binding"
python -B scripts/bind_gather_amounts.py "$ROOT" "$PAIR" "$a/all" "$b/pilot" --pilot
python -B scripts/score_bound_amounts.py "$ROOT" "$AUDIT" "$b/pilot" "$b/pilot_scores" --pilot
python -B scripts/summarize_bound_amounts.py "$b/pilot_scores" "$b/pilot" "$b/pilot_summary" --pilot
python -B scripts/attribute_bound_amounts.py "$ROOT" "$AUDIT" "$b/pilot" "$b/pilot_scores" "$b/pilot_attr" --pilot
python -B scripts/bind_gather_amounts.py "$ROOT" "$PAIR" "$a/all" "$b/all"
python -B scripts/score_bound_amounts.py "$ROOT" "$AUDIT" "$b/all" "$b/scores"
python -B scripts/summarize_bound_amounts.py "$b/scores" "$b/all" "$b/summary" --replay "$a/scores"
python -B scripts/attribute_bound_amounts.py "$ROOT" "$AUDIT" "$b/all" "$b/scores" "$b/attr"
```

A role is a pair of panel names and edge indices with the predicted gathered side first. The training geometry view orients the longer side first and keeps ratios at least 1.10. Two ratios agree if exchanging them preserves both receiving lengths within 3 mm. The program view uses identical declared factors of directed gathers. Keep role pairs with at least eight co-occurrences, at least 80% agreement, and at least three distinct agreeing factors on the first role rounded to three decimals. This learns 1,671 geometry and 1,808 program links.

For each set of positive generated lengths (A,B), minimize the sum of |A/r − B| with r ≥ 1.10. The optimum in 1/r is the weighted median of B/A with weights A, clipped to the allowed interval. Break ties by proximity to the inverse prior. The image prior is the original prediction. Self uses the target measurement alone. The peers variants exclude both target edges and either use every remaining predicted gather or require a learned link. The shared variants greedily group roles in lexicographic order, requiring disjoint edges and all pairwise links. Every group of size at least two receives one estimate from its own measurements, with the geometric mean prior. Use the original prediction for singletons and missing donors.

Read [the totals](../reports/bound_amount_summary_453.csv), [contrasts](../reports/bound_amount_contrasts_453.csv) and [attribution](../reports/bound_amount_attribution_453.csv) together. Eligible means a correctly directed, matched gather. Close means an absolute factor error at most 0.05. Error micro sums absolute errors rounded to millionths per design. The close contrast averages within each of 192 eligible designs. Other contrasts average count or binary differences over 453 inputs. All are multiplied by one million. Positive and negative count designs by the sign of method minus baseline. Lower violation and harm counts are preferable. Fixed and harmed compare with the original geometry. Removed and added compare with the image program solve. The attribution partitions matched seams only. An unmatched generated gather has no independent label. Shape scores are available for the original archive arms only.
