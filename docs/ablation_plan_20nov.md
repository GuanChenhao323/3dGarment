# Ablation plan for the 20 Nov vocabulary freeze (draft for supervisor ruling)

Status: draft, 2026-11-01. Nothing here runs until the supervisor has ruled which arms run and in what order.
Sources: `reports/status_2026-11-06.md` §5 (F1–F3), `docs/DECISIONS.md` D-020, D-026 to D-029, `docs/eval.md` §8.

## 0. Common setup
- **Model and recipe**: the E0 4B pilot unchanged (`configs/sft_qwen3vl_4b_clean.yaml`). That means Qwen3-VL-4B with LoRA
  r 32, 3 epochs, lr 2e-4, global batch 32, seed 0, the clean geo2con condition, and one A800 per arm. Each arm
  changes exactly one thing against this recipe.
- **Data**: the frozen D-019 SFT sets, `~/sim_outputs/sft/clean/`, with 9,925 train, 502 val and 482 test records.
  An arm that needs a rebuild reruns `build_sft_data.py` with the same shards, seed and split. Only its own switch
  differs. The full-harvest shards are not used before the freeze. The 18,498-shard set stays the E0 data.
- **Label state (D-031)**: every trained arm is built from the current shard set `~/sim_outputs/shards_b012`
  (18,498 samples). It was re-flagged to the D-025 state on 30 Oct, after the frozen E0 SFT sets were built from
  its D-019 state. The excluded categories are therefore the D-025 ones: program_mismatch_unexplained (13,164 seam
  relations in the training build) and intent_uncertain (1,955).
  - (ii) carries both categories as declared, the D-020 admissible alternative and what the freeze build does.
  - (i) refuses 2,080 of 9,972 training garments (21 %) on these labels, not the 36 % estimated on the D-019
    targets in §1.
  - Every result row names its shard build and label state.
- **Control (D-031)**: target_completeness `legacy` on the same D-025 shards (`configs/sft_qwen3vl_4b_legacy25.yaml`),
  seed 0, plus seed 1 (`legacy25_seed1`) for the noise floor. The E0 adapter `runs/e0_4b_clean/final` (D-019
  targets) is generated once on the full val set and kept as a reference row tying the ablation to the 6 Nov
  numbers. No arm-minus-control difference is taken against it.
- **GPUs (D-031)**: GPU 0 is held by another user, and GPU 2 lacks the memory for a training run (57.5 GB peak).
  - GPU 3 runs (ii) and then (i). GPU 1 runs legacy seed 0 and then legacy seed 1.
  - Step time is 136 to 177 s on the shared cards, against 36 s at E0. That is about 35 h per arm and about 70 h
    wall for the four.
- **Decision set**: the full val set, 502 records. Test stays untouched for reporting. The step-750 val curve used
  only 128 records, which is too few for the gather numbers.
- **Metrics, all graded as declared (iron rule 1)**:
  - constraint P/R and per-type recall (seam_equal, ease, gather, mirror, dart, dimension);
  - D-026 rejection rate, with reasons, and the bare-stitch share per stitch;
  - the gather seam-line residual |La / r − Lb| on the GT geometry, as the share ≤ 3 mm and p50.
- **Control under both GT views**: the control's single val generation is graded under view (a) and under view (b)
  (§2), so both views exist for the control as well as for the arms.
- **Noise**: a second seed of the control (seed 1, same recipe, about 14 GPU-h) gives the seed-to-seed difference on
  every metric. Each "not more than x pp lower" rule below reads as "not more than max(x pp, the seed-to-seed
  difference on that metric) lower". The same applies to the "at least y pp better" rules. Every comparison also
  gets a paired bootstrap over val garments (2,000 resamples, 95 % CI of the arm-minus-control difference), which
  covers the sampling noise.
- **Cost per arm, from E0 timings on a shared A800**:
  - training is 933 steps × about 36 s, about 9.5 GPU-h, with periodic val generation off and the checkpoint only
    at the end;
  - full-val generation is about 4 GPU-h (test, with 482 records, took 3.9 h under about 98 % shared load);
  - so about 14 GPU-h per trained arm and 4 to 5 GPU-h per decode-only arm.
  - Four GPUs are allowed (1, 2, 5, 6), so up to four arms can run at once. The full harvest is CPU-only and does
    not compete.

## 1. Diagnostic that decides F3 (D-029; CPU, done before any arm)
Bare stitches (a stitch without a seam relation) in the D-019 targets, and their overlap with the model's
bare stitches on test:

| quantity | value |
|---|---|
| train targets: bare stitches / stitches | 13,043 / 288,628 = 0.0452 |
| train records with ≥ 1 bare stitch | 3,531 / 9,925 = 0.356 |
| val targets: bare stitches / stitches (records with ≥ 1) | 533 / 14,050 = 0.0379 (166 / 502 = 0.331) |
| test targets: bare stitches / stitches (records with ≥ 1) | 538 / 13,687 = 0.0393 (156 / 482 = 0.324) |
| test predictions (clean): bare stitches that are bare in the GT target too | 303 / 511 = 0.593 |

Reading:
- The cause is mainly the targets.
  - About 0.04 of predicted bare stitches would overlap with target bare stitches by chance, since that is the
    target bare share. The observed overlap is 0.593.
  - The model's bare share on test (0.037) is close to the target's (0.039). Its rejection rate (0.299) is below the
    rate the frozen test targets would get themselves (0.324).
  - The model reproduces the omission where the data has it.
- 208 of the 511 (0.41) are bare where the target declares a relation. That part is not explained by the data and
  is what §3 would address if it survives a complete target.
- The frozen val and test targets carry the same defect. This is why §2 grades under two views.

Method: `~/scratch/gtbare.py`, `~/scratch/gtfam.py`. Each target is decoded with `text_to_pattern` and the
record's geometry_text, exactly as in predict_sft. Outputs are in `~/sim_outputs/pilot4b/gtbare.txt` and
`gtfam.txt`.

## 2. F3 data arm: complete training targets (D-029; F0 folded in)
- **Hypothesis**: the model leaves stitches bare because the targets do. A target with one relation per stitch
  (iron rule 2) lowers the D-026 rejection rate without lowering per-type P/R.
- **Single change**: how the target becomes complete. The two variants are run as two arms against the control.
  - **(i) exclude**: a garment is removed from training when any stitch has an excluded relation
    (intent_uncertain in the D-019 build). Val and test are unchanged. Cost: 3,531 of 9,925 training garments (0.356) are removed. No family of the 77 is lost entirely. By
    component, the share removed is:
    - highest: bottoms Pants 0.550 and SkirtManyPanels 0.540, uppers FittedShirt 0.466 and Shirt 0.422,
      AsymmSkirtCircle 0.426;
    - lowest: no upper 0.189, PencilSkirt 0.202, GodetSkirt 0.202;
    - most affected families: Shirt/-/SkirtManyPanels 0.769, FittedShirt/-/SkirtManyPanels 0.738,
      FittedShirt/-/Pants 0.695.
    (i) therefore also shifts the training mix towards simpler garments. This is a confound for its comparison with
    (ii), and both views must show it per family.
  - **(ii) carry declared**: the garment is kept, and the excluded relations are written with their declared type
    and r (the program's declaration, never inferred). The taxonomy label goes into the record meta as a provenance
    flag and is not emitted in the target text. This is F0 on the current shards: on D-019 data the switch is
    `drop_uncertain` (D-013/D-017 label filter). `include_program_mismatch_unexplained` excludes nothing there,
    because that category was introduced with D-020, after the D-019 harvest state.
  - **Transfer to the freeze**: the D-019 label intent_uncertain covers what the D-025 state splits into
    program_mismatch_unexplained (2.44 % of relations), uncertain (0.03 %) and B2. The variant decided here is
    therefore "exclude the garment" or "carry the declared relation" for every excluded category. The freeze build
    applies it to the D-025 labels.
  - **Build check, both arms**: the builder refuses a target with a bare stitch (D-029 point 1). A unit test
    asserts that no written record has one.
- **Data**: D-019 shards, rebuilt with one switch each, (i) `exclude_incomplete_garments`, (ii)
  `carry_declared_uncertain`. Both are new data_build switches (code change in `sewable/gen/data.py`, default off).
- **Grading**: two val GT views, both reported.
  - (a) The legacy val targets on the D-025 shards (`sft/legacy25/sft.val.jsonl`), with their bare stitches. A
    relation declared on a target-bare stitch counts as a false positive there, so the precision of (ii) is biased
    low in this view. The E0 reference row is graded under the frozen D-019 val targets as well, to tie it to the
    6 Nov numbers.
  - (b) The complete val targets (`sft/f3ii/sft.val.jsonl`), with excluded relations carried as declared. This is the view the freeze would
    adopt.
  - The relations carried in (ii) are also reported as their own row: recall on them, and their type confusion.
- **Pass criterion, fixed before running**: an arm passes when all three hold.
  - Its D-026 rejection rate on val is at least 10 pp below the control (0.299 on test, to be re-measured on val).
  - Its overall P/R on view (b) is not more than 1 pp below the control.
  - No per-type recall on view (b) falls by more than 2 pp.
  - If both arms pass, (ii) is preferred: it keeps the garments, and (i) removes 36 % of them, unevenly by family. (i) wins
    only if (ii) has a rejection rate at least 5 pp higher.
- **GPU-h**: about 14 per arm, about 28 for both. Control generation, about 4, is shared.
- **If skipped**: the freeze keeps targets that break iron rule 2. The 8B model learns the same 30 % schema
  rejection. Every E1 number for the constrained arms then carries a rejection rate that is a data artefact.

## 3. F3 second arm (only if the data arm still leaves bare stitches in the output)
Run only when the better data arm has a val bare-stitch share above 0.5 % of stitches. (a) runs first: it is
decode-only on the data-arm adapter and settles directly whether forcing turns omissions into type errors. (b) runs
only if (a) fails the half-correct-type criterion. Each is graded as declared.
- **(a) forced completion (decode only; `sewable/gen/force.py`, `scripts/force_complete.py`)**:
  - The single change is a second, constrained decode after the free one. It works on the data-arm adapter, so no
    retraining is needed. For every stitch the free output leaves bare, exactly one relation is appended to the end
    of the constraints list.
    - The model chooses the type and orientation (which edge is the long side): the five candidates seam_equal,
      ease a/b, ease b/a, gather a/b and gather b/a are scored by the model's log-probability from one shared
      prefix.
    - For ease and gather the model writes the factor greedily. It is never taken from the geometry (D-027).
  - The free decode is unchanged. P/R on the stitches it covered is therefore identical to the data-arm adapter's,
    and only the appended relations differ.
  - Why not a grammar: the canonical target groups the seam relations by type, each group sorted. "Exactly one
    relation per stitch" is then a partition of the stitch list into three sorted subsequences, which an EBNF can
    only express with a state per subset of stitches. The decoder accepts relations in any order, so appending
    reaches the same constraint without xgrammar.
  - Grading: a forced relation is the model's declaration and is graded like any other (iron rule 1). A wrong type
    is a false positive for the predicted type and a miss for the GT type. The appended relations are also their
    own row:
    - count, and type accuracy against the GT;
    - the share that is seam_equal;
    - for appended gathers, the seam-line residual;
    - stitches left bare because no factor was written, or the free output was not parseable.
    The half-correct-type criterion applies to this row.
  - GPU-h: about 2 to 5, one scoring pass per candidate per bare stitch plus a short factor decode.
- **(b) fixed stitch order (retrain)**:
  - The single change is the serialisation of the target. Today `pattern_to_obj` sorts the constraints by
    constraint token, then by text, so the seam relations appear grouped by type and in no relation to the stitch
    list. The variant writes the seam relations first, one per stitch, in the order of the input stitch list
    (relation k belongs to stitch k). The other constraint types follow as today. Tokens and decoder are
    unchanged, because the decoder matches relations by edge pair.
  - Grading: as declared, the same metrics.
  - GPU-h: about 14.
- **Pass criterion**: the bare-stitch share on val falls below 0.5 % and the rejection rate below 5 %, with the same
  no-regression conditions as §2. For (a), additionally, at least half of the appended relations have the GT type.
  Below that, forcing is converting omissions into errors and is not adopted.
- **If skipped**: the residual omissions stay as D-026 rejections, which are reported honestly.

## 4. F1 gather ratio
- **Hypothesis**: the gather r error, with a p50 residual of 9.9 mm and 0.27 of residuals ≤ 3 mm, is a
  length-estimation problem, not an intent problem. The model detects the gather (type recall 0.77) but cannot
  estimate the length ratio from the geometry text.
- **Single change**: each stitch in the geo2con input geometry carries the arc lengths of its two edges in mm.
  The target is unchanged, and r stays the declared quantity (D-027).
- **Data**: D-019 sets rebuilt with the switch `stitch_lengths_in_input` (new). It goes on top of the F3 winner if
  that has been adopted, otherwise on the frozen set.
- **Caveats**:
  - The lengths make the measured ratio directly readable. The model could learn type = f(ratio) instead of the
    declaration. The arm therefore also reports the share of type decisions that agree with a pure ratio threshold
    (ease ≤ 1.08 < gather) on val. That includes the val relations whose GT type disagrees with the threshold,
    where following the ratio is wrong.
  - Iron rule 1 is untouched. The lengths are input features. The declaration is still the model's output and is
    graded against the declared GT. The guard checks whether the model has collapsed onto the ratio shortcut,
    which would show up as a drop in recall on the GT-disagrees subset.
  - The change exists only for geo2con. In the full image/text-to-pattern task there is no input geometry. If
    F1 passes, the transferable form (the model writes edge lengths of its own geometry before the relations) is a
    separate decision.
- **Pass criterion**:
  - The gather residual ≤ 3 mm share on val rises by at least 10 pp.
  - Gather type recall is not more than 2 pp lower.
  - Overall P/R is not more than 1 pp lower.
  - On the GT-disagrees-with-threshold subset, per-type recall is not more than 5 pp lower.
- **Sparse injection (D-039, on the adopted F1p recipe)**: the 502 val ids, vertex noise 0, seam error 2–10 mm on
  each stitch with probability 0.1 (at least one), seed 0, targets unchanged, lengths from the injected geometry.
  (S1) On the injected GT seam_equal stitches, the share predicted ease or gather by F1p is not more than 5 pp above
  f3ii's, paired interval. Results in reports/ablation_f1_perturbed.md §8. Passed (D-040): F1p 8 of 1,066 (0.75 %).
- **GPU-h**: about 14.
- **If skipped**: gather stays the weakest type (full recall 0.38). The freeze decides between a quantised r
  vocabulary and the free numeric r without evidence. The r distribution (1,237 distinct values) already argues
  against quantising.

## 5. F2 largest garments
- **Hypothesis**: raising the target cap brings in the largest garments without hurting the rest.
- **Single change**: `max_target_tokens` from 4,000 to 6,000 (and `data.max_length` if the prompt plus target
  exceeds 12,288).
- **Data**: D-019 rebuild. In training it adds back 86 of the 10,995 garments (0.8 %). Val gains 7 records, test 4.
- **Problem with deciding it**: only 7 val records are affected, too few to measure an effect on large garments.
  The full harvest will contain more of them, but only after the shards are rebuilt and the split is fixed.
- **Pass criterion, if run**: the 7 large val garments parse and are scored, reported individually, with no
  regression over 1 pp on the other 502 records.
- **GPU-h**: about 14, plus memory for the longer sequences (about 1.5× the activation memory on those records).
- **If skipped**: the paper states that E0 numbers cover garments up to about 24 to 32 panels and 66 to 86
  stitches. 0.8 % of garments fall outside.
- **Ruling (supervisor, pre-review)**: skip at the freeze, re-test on the full-harvest shards, and the paper carries
  the scope sentence.

## 6. Order and budget (lean)
1. §1 diagnostic (CPU).
2. §2 per D-031: GPU 3 runs (ii) and then (i), GPU 1 runs legacy seeds 0 and 1. About 70 h wall at the current
   shared-card pace. E0 reference generation runs on GPU 2.
3. §4 F1, on top of the §2 winner, about 14 GPU-h.
4. §3(a) only if §2 leaves bare stitches (about 5 GPU-h), §3(b) only if (a) fails. §5 deferred.

Total without §3: about 60 GPU-h. With §3(a): about 65. All of it fits before 20 Nov on the four allowed GPUs.

Training budget on shards_full (D-032, lead item):
- 213,636 shard train records, about 12.5× the pilot, before the SFT builder's too_long drop (about 1 % in the pilot).
- With no `limit` and a global batch of 32, that is about 6,680 steps per epoch.
- On a free A800 the measured pace is 35–39 s per step: seed 1 ran 34–37 s per step once it had GPU 0 to itself, and
  F1 runs 38.8 s per step alone on GPU 1 (400 W at the power limit, 1,380 MHz, no throttle flag), about 5 % slower
  than seed 1, in line with its +9 % input text. One epoch on the freeze set (211,374 records, 6,606 steps) is
  therefore about 64–72 h, two about 128–143 h. (Corrected 2026-11-04: the earlier 17.4 s per step figure is not
  supported by any training log; no run has gone faster than 34 s per step.)
- On a shared card the pilot ran at 130–177 s per step, about 4× slower. The run therefore needs a card it does not
  share.
- The number of epochs for generator v1 (18 Dec) and the GPU booking are the lead's call.

## 7. Blocked on the external baselines (on hold by the lead)
- Not runnable until AIpparel, SewFormer and SewingLDM weights or outputs arrive:
  - the D-003 seam census for those three arms;
  - the E1 "baseline + projection repair" arms;
  - any freeze question judged on free-form census numbers.
- None of §1 to §6 depends on them.
