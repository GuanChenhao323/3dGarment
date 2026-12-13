# Paired 8B decoding with generated edge references

The original image adapters were trained to write a complete JSON document in one response. The geometry target ends after the stitches. The program target adds a parallel list of instructions. Both receive the same image and prompt. The original smoke generation called the generic greedy generator without a grammar. A post-generation validator can reject a broken document, but it cannot affect the choice of the next token.

## What is constrained

The [prefix recognizer](../scripts/stitch_prefix.py) accepts the compact serialization used by this paired study. It tracks generated panel and stitch counts, distinct panel names, two or more vertices per panel, one boundary edge per vertex, curve arities, placement fields, and the set of unused edge addresses. A completed edge reference consumes that address. A stitch takes two references and an orientation bit. For the program arm, the number of instructions must match the stitch count. Equality takes one symbol. Ease and gather take a type, a donor bit and a scalar. The scalar is checked against the schema at the completion of the instruction.

Panel names and coordinates are generated. The decoder receives no inventory of allowed styles, no counts from the target and no target correspondence. It does not test whether a curve is realizable or the intended garment can be assembled. The syntax covers the paired serialization with implicit cyclic indexing and an explicit placement on every panel. It does not implement all variants of SGSL.

The [greedy processor](../scripts/stitch_greedy.py) tracks one state per batch row. It first tries the model's highest-scoring token. On an invalid transition it tests candidate pieces in decreasing logit order, filtering to possible initial characters in the Qwen ASCII vocabulary. A token can span multiple structural fields. Completed rows request the end token. The model can still make an earlier commitment for which no legal continuation exists, or remain in a list of vertices up to the token limit. These failures retain the raw text privately and receive an empty scored answer. There is no backtracking or silent addition of seams.

## Target replay

The [replay audit](../scripts/audit_stitch_prefix.py) accepted the 10,000 training pairs and 500 development pairs in both serializations, checking that the only target difference is the relations field. The first eight training and eight development pairs also replayed one token at a time under both tokenizers, with identical text and token counts. We did not decode any reserved image.

| Original greedy output | Complete under this grammar | Invalid transition | Incomplete prefix |
|---|---:|---:|---:|
| 4B geometry | 2 | 3 | 3 |
| 4B program | 0 | 3 | 5 |
| 8B geometry | 1 | 7 | 0 |
| 8B program | 1 | 5 | 2 |

The grammar requires a canonical field order and representation. Some other serializations are valid under the independent parser. We report both checks to avoid attributing a difference in serialization to an improvement in geometry.

## Paired conditions

We repeat inference with the two original 8B LoRA adapters trained on 128 samples for 16 updates each. We hold the prompt, eight validation images, order, model, adapter digests, batch size of two and 8,192-token cap fixed within each arm. Only the constrained processor and its failure policy change. This is a small decoding test. Eight examples from short training runs cannot establish which model performs better after training.

The [original evaluator](../scripts/score_stitch_program.py) measures T2 on all generated stitches and requires at least one match. Strict additionally requires a complete nonempty initial correspondence. The stronger verification used in the 500-image vector studies includes further checks. The geometry and program arms use different adapters and can generate different stitch sets. Within an arm, raw, equal and declared variants start from the same drawing. Only the program arm can execute its own predicted instructions. Declared uses matched reference information for diagnosis.

## What changed in the 8B pilot?

| Decode and scored output | Canonical syntax / 8 | Parsed geometry / 8 | At least one match / 8 | Matched stitches / 242 | T2 / 8 | Strict / 8 | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original geometry, raw | 1 | 2 | 1 | 1 | 1 | 0 | .0092 | .0250 |
| Constrained geometry, raw | 8 | 8 | 2 | 2 | 1 | 0 | .1348 | .0292 |
| Original program, predicted solve | 1 | 2 | 2 | 2 | 2 | 0 | .0267 | .0293 |
| Constrained program, predicted solve | 5 | 5 | 1 | 1 | 1 | 0 | .0722 | .0043 |

The [score replay](../reports/prefix_pilot_scores.csv) includes all four program-arm treatments and all three geometry controls. It recomputes the summaries from the original scores, checks the text digests and compares each adapter against its own initial protocol. All decoded drawings lack complete correspondence. For the constrained geometry arm, six of eight parsed drawings have no matched seam at all. A T2 pass with a single matched seam gives little evidence of target recovery.

The [intervention audit](../reports/prefix_interventions.csv) counts 33 changed token decisions per arm. Of these, 29 in geometry and 26 in program were in edge address fields. There was no intervention inside the instruction list. The program arm emitted 82 equalities on its five completed examples, with no gather or ease. Its equal and predicted scores coincide. The first eight training and development examples used for serialization checks do not provide any inference inputs beyond the designated validation images.

Two program responses continued emitting vertices to the 8,192-token cap. Both were identical to their respective unmasked responses, with zero token interventions. The prefix rule allows variable-length boundaries. In a third failure, the model committed to ten stitches and used every generated edge in the first four. No unused address was available to start the fifth. This is a dead end under the one-partner representation. The recognizer handles local legality and checks counts as fields close. It cannot guarantee that a valid completion exists.

The results isolate a parsing improvement and a remaining failure to predict target structure. We retain the failures and compare the larger training run on the same images before considering changes to the representation or a broader evaluation. The two pilot adapters are too weak to evaluate the benefit of predicting different fabric allowances.

## Reproduction

Use the frozen 4B and 8B study roots as Small and Large, the server interpreter as PY, and the original reference file as REF. The paired files must already be prepared with the original model checksums and completed short training runs. Use fresh Audit, Trial and Fits directories in the server home. GPU is the original pilot device identifier. Commands assume a clean checkout at the selected revision.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
rev=$(git rev-parse HEAD)
mkdir -p "$Trial" "$Fits"
"$PY" -B scripts/audit_stitch_prefix.py "$Small" "$Large" "$Audit" --first
"$PY" -B scripts/audit_stitch_prefix.py "$Small" "$Large" "$Audit"
bash scripts/run_prefix_pilot.sh "$PY" "$Large" "$Audit" "$Trial" "$GPU" "$REF" "$rev" >"$Trial/run.log" 2>&1
"$PY" -B scripts/report_prefix_pilot.py "$Large" "$Trial" | cmp reports/prefix_pilot_scores.csv -
"$PY" -B scripts/prefix_interventions.py "$Trial/pred" "$Audit" | cmp reports/prefix_interventions.csv -
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_stitch_prefix.py tests/test_stitch_greedy.py tests/test_prefix_pilot_tables.py
```

The [separate development queue](../scripts/run_paired_development.sh) is for two new full training runs. It refuses existing model destinations. Run it only for a fresh pair. It validates the split manifest, the frozen recipes, the output location and the longest program example. The memory check computes loss and gradients on one training input without any optimizer update. The single device must pass six successive idle samples before each phase. The queue ends after the paired fits. It has no test inference step.

```bash
bash scripts/run_paired_development.sh "$PY" "$Large" "$Trial" "$Fits" "$GPU" "$rev" >"$Fits/run.log" 2>&1
```

The full development configuration uses 10,000 training images, 500 validation images and 314 planned updates per arm over two epochs. Per epoch the geometry targets contain 17,545,377 tokens and the program targets 18,847,916. The same optimizer schedule therefore entails unequal target token budgets. This schedule alone provides no model-quality evidence.
