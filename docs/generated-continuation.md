# Does a program help on a drawing from a different generator?

In the [paired image study](paired-validation.md) the geometry and program adapters may generate different pieces and stitches. A change in their scores could come from a different drawing, a different set of instructions or both. We introduce a third condition, **Continued**, to separate these effects. It is a diagnostic using both adapters. It costs an additional image pass and uses the results of two training runs. The [proposal's E1 comparison](proposal/FYP-2026-038_Proposal_v5_EN.pdf) retains its original 2,000 paired inputs and T2 endpoint.

## Information available at each step

| Condition | Drawing and pairs | Instructions before solving | Access to target at inference |
|---|---|---|---|
| Geometry raw | Geometry adapter | No solve | None |
| Geometry equal | Same as raw | Equality on every pair | None |
| Continued | Same as raw | Program adapter conditioned on the image and the generated drawing | None |
| Geometry declared | Same as raw | Reference instructions on independently matched pairs only | Diagnostic only |
| Program raw | Program adapter | No solve | None |
| Program equal | Same as program raw | Equality on every pair | None |
| Program predicted | Same as program raw | Program adapter's own continuation | None |
| Program declared | Same as program raw | Reference instructions on independently matched pairs only | Diagnostic only |

Compare Continued against Geometry equal and Program predicted against Program equal. These contrasts change the requests on a fixed drawing. They also compare against leaving that drawing alone. Comparing Continued with Program predicted changes the drawing and can change the following instructions. The declared conditions leave unmatched pairs out of their solve. All conditions face the same independent scoring rules, including equality on unmatched output seams. A declared solve cannot insert a missing edge.

[PatternGSL](https://arxiv.org/pdf/2606.24564) writes explicit panel and edge references and checks them in the decoder. [SewFusion](https://arxiv.org/pdf/2609.23548) exposes a geometry predictor to generated topologies during training. Here we keep both trained adapters frozen. We supply a generated prefix to examine how instruction predictions behave when the upstream geometry changes. Any benefit from training on similarly generated prefixes remains an open question.

## Keeping the geometry fixed

The [continuation decoder](../scripts/continue_generated_geometry.py) checks that the geometry response passed the existing recognizer and independent parser. It keeps the original text through the closing bracket of the stitch list, replaces the final object terminator with the start of the relations field, and stops the prefill directly after the last letter of the field name. The model receives the original image prompt and that prefix. Token IDs at the end of the multimodal prompt must equal the standalone prefix encoding. The program grammar resumes with every original stitch counted and no instruction assigned. The remaining punctuation and all rule values are decoded greedily, one drawing per batch.

The answer limit of 8,192 tokens counts the re-encoded prefix and the generated suffix together. This limit applies to the resulting program, not to the compute of the first adapter. An incomplete suffix cannot yield credit for an implicit list of equalities. A prior generation failure is kept as a failure. The [grader](../scripts/grade_generated_geometry.py) checks the exact geometry substring, replays the frozen scores and compares raw, equal, declared, stage, topology and the initial reference map across the two reads of the same drawing.

The [token audit](../scripts/audit_relation_boundary.py) uses labels outside inference. On each of the 500 validation documents we keep the original list, then separately set its first entry to equality, gather at 1.2 or ease at 0.05. [All 2,000 encodings](../reports/continuation_tokens.csv) preserve the chosen boundary. Cutting immediately after the opening list bracket also worked on this sample. The largest answer required 4,988 tokens. This calibration does not predict response length on model outputs.

## Evaluation

The [capacity stages](edge-capacity.md) assign one first obstacle to each drawing. They include generation failure, missing sewn panels, missing edge slots, geometric assignment and stitch errors. The unseen subgroup uses a canonical contour graph including the orientation and subdivision of every boundary. Each pilot uses its own training inventory. An unseen graph may still belong to the same component library.

We [report checker outcomes](../scripts/count_generated_spr.py) before and after requiring target correspondence. The checker uses transferred rules where available and equality elsewhere. Checker T2 requires no structural or seam failure. Checker SPR also requires no cutting failure. The paired variants require at least one matched seam and evaluation of every generated pair. A verified design must have a complete initial bijection, paired SPR, directed residuals at most 3 mm and a complete, unchanged, directionally valid correspondence after independent rematching. Exact verification additionally requires the correct contour graph. Joint also requires all instruction types, donors and amounts correct at the 3 mm tolerance on the reference receiver.

IoU and stitch F1 count failed generations as zero. Contour Chamfer is in micrometres over the recorded measurable outputs. Raw rows receive zero instruction credit by convention. The declared rows use independent information. The denominator for overall instruction recovery includes every reference stitch. Matched instruction counts separately show how much can be tested at available addresses.

## What the small models can test

The [short pilot](stitch-prefix-pilot.md) used 128 training examples and 16 updates per adapter. We retained its eight images and all original predictions. The extra conditional pass ran one drawing at a time in float32 on CPU. The original predictions used GPU inference. This small check can establish that the mechanism works on model outputs. Its results cannot measure the benefit of joint training at scale.

All eight continuations finished. The program predicted equality for all 126 generated stitches. [Scores](../reports/continuation_smoke.csv) match Geometry equal, including the loss of one initial match after solving. The 242 reference stitches include 32 gathers and ten ease joins. Only two address pairs matched initially, both plain. Predicting no gathers is observable. Recognition of a correctly addressed gather is untested here.

The [structure breakdown](../reports/continuation_structure.csv) places five geometry drawings in the panel shortage group and three in the edge shortage group. Of the joint responses, three were rejected, four lacked panels and one lacked edge slots. No change in partner or instruction alone can recover the missing structure under the one-edge-per-side model.

| Eight inputs | Checker T2 | Paired T2 | Checker SPR | Paired SPR | Verified |
|---|---:|---:|---:|---:|---:|
| Geometry raw | 6 | 1 | 5 | 1 | 0 |
| Geometry equal | 6 | 1 | 5 | 1 | 0 |
| Continued | 6 | 1 | 5 | 1 | 0 |
| Program predicted | 4 | 1 | 1 | 1 | 0 |

Five of the six checker T2 passes on Geometry raw have no matched target seam. The [full checker breakdown](../reports/continuation_sewcheck.csv) retains every failed generation. It counts one partial SPR pass and zero complete SPR passes per policy.

## Positive control on 500 exact development targets

The [identity audit](../scripts/rematch_target_programs.py) reuses the archived [reference replay](paired-validation.md) and recomputes full-precision vertices from the recorded operations. Exported vertices can be rounded. Each replay must recover the stored pattern and reproduce both post-solve IoU and stitch F1 to the reported precision. All 14,266 target instructions agree between the embedded and transferred versions. The table uses correct geometry and links at input, with the original target programs available only for the embedded operation. These are calibration scores, not predictions or a theoretical upper bound.

| Target policy | T2 | Paired SPR | SPR and perfect F1 | Verified | Verified on seen / 389 | Verified on unseen / 111 |
|---|---:|---:|---:|---:|---:|---:|
| Original coordinates | 282 | 257 | 257 | 256 | 230 | 26 |
| Equality | 174 | 157 | 157 | 156 | 140 | 16 |
| Embedded program | 448 | 384 | 379 | 377 | 309 | 68 |

[The detailed counts](../reports/target_identity.csv) show that two of the 379 embedded passes with perfect F1 fail the directed 3 mm check. Their three offending seams all concern ease. Two received a passing ratio grade and one a warning under the frozen checker. No additional design failed solely because of an identity change after these filters. In the unseen group correct program execution verifies 68 versus 16 for equality, given the correct target drawing. A weak result on model outputs can therefore coexist with a substantial benefit on a complete and correctly addressed drawing.

## Reproduction

Start from the [paired setup](paired-validation.md#reproduction) and its existing Trial, Replay, Fits and Validation roots. Use fresh project directories in the server home for Smoke, Calibration and Continued. Run the smoke and calibration on CPU. The optional development driver waits on the validation lock, checks that the base summaries have been written and uses the original assigned GPU only after the idle window. It verifies the first eight before advancing to 500. It does not read the test split.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$Smoke" "$Calibration" "$Continued"
cpu=(nice -n19 "$PY" -B)
for n in 8 500; do
    "${cpu[@]}" scripts/audit_relation_boundary.py "$Large/paired" --n "$n" > "$Smoke/token_$n.csv"
done
cmp reports/continuation_tokens.csv "$Smoke/token_500.csv"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "${cpu[@]}" scripts/continue_generated_geometry.py "$Large" "$Trial/pred" "$Smoke/answers" --cpu
"${cpu[@]}" scripts/grade_generated_geometry.py "$Large" "$Trial/pred" "$REF" "$Smoke/audit" --bridge "$Smoke/answers"
"${cpu[@]}" scripts/count_generated_spr.py "$Smoke/audit" > "$Smoke/spr.csv"
cmp reports/continuation_smoke.csv "$Smoke/audit/first/scores.csv"
cmp reports/continuation_structure.csv "$Smoke/audit/first/capacity.csv"
cmp reports/continuation_sewcheck.csv "$Smoke/spr.csv"
recheck=("${cpu[@]}" scripts/rematch_target_programs.py "$Large" "$REF" "$Replay" "$Calibration")
"${recheck[@]}" --first
"${recheck[@]}"
cmp reports/target_identity.csv "$Calibration/all/scores.csv"
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_continue_geometry.py tests/test_grade_generated_geometry.py tests/test_continuation_tables.py
bash scripts/run_generated_continuation.sh "$PY" "$Large" "$Fits" "$Validation" "$Continued" "$GPU" "$REF" "$(git rev-parse HEAD)" > "$Continued/run.log" 2>&1
```

In the 500-input diagnostic, report the paired counts on each contrast and resample designs jointly. Availability of a generated address can differ by method. Interpret a reduction in absolute residual failures alongside matched and missing counts. The primary T2 test on held-out designs will require its own generation records.
