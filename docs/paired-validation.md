# Calibrating the paired 8B evaluation

The [completed 500-image comparison](paired8-results.md) reports independent generation, trained controls and diagnostic replays. The calibration below uses supplied target drawings.

The image experiment asks whether a model benefits from producing executable relations. Before comparing adapters, we measured how the evaluator scores an exact copy of the validation target. This separates failures already present in the target from failures during generation.

## Inputs and separation

The paired development list contains 500 designs. The two target files have identical design, garment and image fields at every rank. Each has a unique independent validation reference. The short pilot used a different sample. Only two of its eight designs occur in the full list, at positions 281 and 492. The first eight full validation inputs therefore cannot be paired with the eight short-pilot results to estimate the effect of training.

The [calibration script](../scripts/replay_development_targets.py) submits the serialized program label as a response to the unmodified [paired evaluator](../scripts/score_stitch_program.py). All policies start from the same target drawing and pairings. Raw leaves the coordinates alone. Equal asks every pair to match lengths. Embedded uses the label's own instructions. Transferred uses the independently matched declarations. These last two policies are named predicted and declared in the evaluator. No policy in this calibration involves model prediction. Calibration does not establish an upper bound on T2. A different drawing could better satisfy the declarations.

The initial correspondence stays fixed when scoring seam requirements. Post-solve IoU and F1 recompute geometric correspondence. T2 allows warnings and requires a match. Strict also requires a complete nonempty initial correspondence. T1 inspects individual cuts and can fail even when T2 passes. The independent evaluator also allows orientation warnings. A T2 pass alone cannot establish correct donor direction or a usable garment.

## Separate ease diagnostic

The [original endpoint step](../scripts/solve_local_seam_graph.py) activates a seam above a common 3 mm residual. For declared ease cap c and lengths D and R, the directed residual is max(0, D/(1+c) − R, R − D). The [checker](../sewable/check/t2_seams.py) passes ease within 1 mm, then tests an 8% ratio bound and the deficit for a warning. It can also swap sides after an orientation warning. A seam with residual at most 3 mm can therefore fail.

The [extra step](../scripts/refine_directed_ease.py) operates after the original step. It activates only endpoints on ease seams above 1 mm and freezes circular arc endpoints. A linear program targets 0.99 mm on ease, penalizes other seam excess and additional motion, and bounds each vertex's total L1 displacement from the original target by 10 mm. After remeasuring the curves, it accepts a step only if directed ease excess decreases, no previously satisfied 1 mm ease requirement breaks, no seam crosses 3 mm from below or worsens above it, and no new cut failure or degenerate edge appears. The step uses only the supplied operations and geometry. [Independent scoring](../scripts/grade_target_ease.py) runs after the choice. The first eight examples informed this diagnostic and remain in its exploratory totals.

## Calibration results on all 500 targets

All 14,266 initial pairs matched. The embedded and transferred operation lists agreed on every design. The [replay totals](../reports/target_replay.csv) and [extra ease step](../reports/target_ease.csv) use the same 500 designs. The last two count columns are [intersections on each design](../reports/target_joint.csv).

| Policy | Failed seams | T2 | No T1 failure and T2 | Also post-solve F1 = 1 | Mean IoU | Mean F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 659 | 282 | 257 | 257 | 1.000000 | 1.000000 |
| Equal | 2,556 | 174 | 157 | 157 | .981445 | .980779 |
| Embedded | 151 | 448 | 384 | 379 | .997189 | .994500 |
| Transferred | 151 | 448 | 384 | 379 | .997189 | .994500 |
| Embedded plus extra ease step | 134 | 462 | 394 | 389 | .997137 | .994239 |

Equal repairs 331 seams and breaks 2,228 previously passing seams, including 2,220 gathers. It gains 50 T2 passes and loses 158, introducing cut failures on 38 designs and clearing three. Embedded repairs 508 without introducing a seam failure. It gains 166 T2 passes and loses none. All 75 designs with a cut failure before Embedded retain one. Of the 448 passing T2, 64 still fail a cut check and another five lack perfect stitch F1 after rematching. A perfect starting correspondence does not guarantee a perfect post-solve score.

Of the 1,089 ease instructions after Embedded, 97 have a directed residual above 1 mm. Of 23 independent ease failures, 19 lie within 3 mm. The extra step moves 50 designs, repairing 17 seams with no new failures on the fixed map. It adds 14 T2 passes and ten designs passing all three checks. Mean IoU falls by .000052 and mean stitch F1 by .000261. All 17 repairs are accounted for by ease. The 134 remaining failures comprise 82 gathers, 46 plain seams and six ease seams.

This is evidence that executing the right declarations can help even on the target drawing. The large cost of Equal comes predominantly from suppressing intended gathers. Neither effect tells us how often the model can generate the correct references or recover their declarations. The extra step remains separate from the frozen image experiment. Its next test should hold generated geometry fixed and compare predicted instructions with transferred ones, tracking newly broken seams and post-solve correspondence.

## Paired image inference

The [validation queue](../scripts/run_paired_validation.sh) waits for the training lock and verifies both completed fits. Its [decoder](../scripts/decode_paired_development.py) checks the preflight record, trained adapter hashes, image manifest, prefix code and scorer. At generation time each model receives a single image and the common prompt. The two arms use deterministic greedy decoding, identical grammar checks on shared fields and an 8,192-token cap. Completed syntax is checked again before scoring. A dead end or incomplete sequence retains its raw tokens privately and contributes a rejected response. No target program enters the image decoder.

The batch size is eight in both arms, compared with two in the separate short pilot. Stage one grades the first batch from each arm. Verification checks the prompts, output order, failure accounting and all 56 policy rows. Progression does not depend on quality. Stage two reuses the stored first outputs and generates the remaining 492 per arm, ending with a batch of four. The full score table must reproduce all first-stage rows. A CPU rehearsal on the original 16 pilot responses produced a byte-identical score table after regrouping. It exercises the scoring path only. The queue never invokes reserved test inference.

## Reproduction

Use the server paths from the [pilot setup](stitch-prefix-pilot.md#reproduction). Trial is the completed constrained pilot and Fits the paired training directory. Use fresh, separate home directories for Replay, Ease and Validation. Keep all predictions, references, manifests and individual traces private.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
rev=$(git rev-parse HEAD)
mkdir -p "$Validation"
replay=("$PY" -B scripts/replay_development_targets.py "$Large" "$REF" "$Replay")
ease=("$PY" -B scripts/grade_target_ease.py "$Large" "$REF" "$Replay" "$Ease")
"${replay[@]}" --n 8
"${replay[@]}" --n 500 | cmp reports/target_replay.csv -
"${ease[@]}" --n 8
"${ease[@]}" --n 500 | cmp reports/target_ease.csv -
"$PY" -B scripts/replay_joint_checks.py "$Replay" "$Ease" | cmp reports/target_joint.csv -
"$PY" -B scripts/decode_paired_development.py "$Large" "$Fits" "$Trial" "$Validation" prepare
bash scripts/run_paired_validation.sh "$PY" "$Large" "$Fits" "$Trial" "$Validation" "$GPU" "$REF" "$rev" >"$Validation/run.log" 2>&1
```

## Attributing paired changes

The [paired partition](../scripts/partition_paired_t2.py) reconciles the difference between the program generator with predicted instructions and the raw geometry generator along two paths. The first changes generators before applying equality. The second applies equality before changing generators. Both finish by comparing predicted instructions with equality on the program generator's own drawing. We report gains and losses for each step with the same input ranks, including rejected generations. Only net differences telescope. A design can win and then lose along the same path.

The script splits cases by initial completeness under the two generators. Completeness depends on the generated geometry. This is a descriptive breakdown. A T2 gain confined to partial correspondence or present before solving cannot establish an effect of predicted instructions on complete designs.

```bash
"$PY" -B scripts/partition_paired_t2.py "$Large/validation8" --smoke
"$PY" -B scripts/partition_paired_t2.py "$Validation/first"
"$PY" -B scripts/partition_paired_t2.py "$Validation"
```

The first line is a reader test using the earlier eight-input archive with its sibling score_validation8 directory. It reproduces one more T2 pass before any solving and zero strict passes under both generators. Run the other lines only after their respective paired scores are sealed. The original paired statistics remain unchanged.

### Recovering a numerical instruction from the drawing

The [measurement controls](paired-amounts.md) keep type and donor fixed while separately replacing gather ratios and ease caps. The analysis includes source flags, a training-mode control, and common ease refinement on both sides. The paired image comparison retains the frozen scoring procedure.
