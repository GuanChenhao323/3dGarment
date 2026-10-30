# `sewable/gen`: the constrained-sketch generator (R2)

A Qwen3-VL model reads an image and/or a text and writes **SGSL** text: rough panel geometry in PatternGSL-style
JSON, the stitches, and the constraint graph (the ten types of CONVENTIONS §8). The text is parsed into
`Pattern + ConstraintGraph`, and the solver (R3) projects the geometry onto the constraints. The model draws
roughly and states the rules. The solver owns the numbers.

```python
from sewable.gen.schema import CONSTRAINT_TOKENS, pattern_to_text, text_to_pattern, json_schema, grammar_ebnf
from sewable.gen.schema import geometry_text, constraints_text, token_stats, mirror_panel, is_rejected
from sewable.gen.data import build_sft_jsonl, dry_run, build_messages, enforce_split_hygiene
from sewable.gen.data import target_type_set, filter_graph, perturb_pattern                    # D-005, D-002
from sewable.gen.train import main, load_config, assistant_label_mask, evaluate_generations   # torch lazy
from sewable.gen.infer import generate, generate_many, postprocess, InferConfig               # torch/vllm lazy
from sewable.gen.metrics import constraint_pr, aggregate_pr, geometry_delta
from sewable.gen.grammar_check import check, conforms                                          # pure-python EBNF
from sewable.gen.synth_data import synth_dataset, make_sample, render_pattern_png              # offline fixtures
```
Scripts: `scripts/build_sft_data.py` (also `--dry-run`), `scripts/train_sft.py`, `scripts/infer.py` (also `--replay`).
Configs: `configs/sft_qwen3vl_8b.yaml`, `configs/sft_qwen3vl_4b_pilot.yaml`, `configs/deepspeed_zero{2,3}.json`.

## 1. Format spec (SGSL, `FORMAT_VERSION = "sgsl-1"`)

One garment is one compact JSON object. It has no whitespace and a fixed key order, and the EBNF in
`grammar_ebnf()` describes it exactly:

```
{"meta":{"units":"mm","n_panels":P,"n_stitches":S,"compact_mirror":0|1},
 "panels":[{"name":N,"verts":[[x,y],...],"edges":[EDGE,...](,"ep":[[i,j],...])(,"roles":[ROLE,...])(,"place":[tx,ty,tz,rx,ry,rz])}, ...],
 "stitches":[[[panel,edge],[panel,edge],flip], ...],
 "constraints":[CONSTRAINT, ...],
 "quantities":[[name,kind,[ref,...]], ...]}
```

**Geometry.**
- All coordinates are integers in mm. Rounding to 1 mm costs at most 0.5 mm per axis, and the solver supplies
  the precision afterwards. NGL and GarmentGPT both report that VLMs regress precise numbers poorly.
- Panels are sorted by name. Each loop is CCW and canonical: vertex `k` is the start of edge `k`, and edge `k`
  runs from `k` to `k+1`. When the input is not in this order, `pattern_to_text` canonicalises it and remaps
  every vertex reference (`tangent`, `dart` apex). Panels that are not a closed loop keep their vertices and
  write their endpoints explicitly in `"ep"`.
- `EDGE` takes one of four forms:
  - `["line"]`: a straight edge with no parameters (PatternGSL). Most garment edges are straight.
  - `["quad",[dx,dy]]`: the control point minus the chord midpoint.
  - `["cubic",[dx1,dy1],[dx2,dy2]]`: `c1 - start` and `c2 - end`.
  - `["arc",r,large,"L"|"R"]`: radius in mm, the large-arc flag, and the side of travel the centre lies on.

  All curve parameters are relative to the **rounded** endpoints, so decoding is exact up to rounding.
- `roles` are optional (`seam|hem|opening|fold|dart_leg|unknown`). The compiler uses them for allowance.
  `place` is optional: the 3D translation in mm plus XYZ Euler angles in degrees.

**Stitches** have the form `[A, B, flip]`, where `A` and `B` are edge references `[panel NAME, edge INDEX]`.
The stitch carries no intent. Intent is the declared seam relation in the constraint list (CONVENTIONS §3,
§8.3), and `text_to_pattern` sets `Stitch.type` from it (`seam_equal→plain`, `ease`, `gather`). A stitch
without a seam relation keeps `type="unknown"`, and the problem is reported. Intent is never inferred from
geometry.

**Constraints** use exactly the ten types with positional arguments:

| token | arguments | precision |
|---|---|---|
| `["seam_equal", A, B]` | edge refs | |
| `["ease", A, B, r_max]` | long side first | 3 decimals |
| `["gather", A, B, r]` | gathered side first, r ≥ 1.10 | 3 decimals |
| `["mirror", pa, pb, [px,py], [dx,dy]]` | axis in panel_a's frame | point mm, dir 3 decimals |
| `["dart", L1, L2, [panel, apex_vertex]]` | | |
| `["dimension", quantity, value_mm, soft(0/1)(, "expr")]` | quantity declared in `quantities` | value mm |
| `["tangent", panel, vertex]` | | |
| `["notch_pair", A, s, B, t]` | arc-length fractions | 3 decimals |
| `["grain", panel, [dx,dy]]` | | 3 decimals |
| `["fold", panel, edge]` | | |

Constraints are sorted by type (in `ALL_TYPES` order) and then by text. Decoded constraints get
`provenance="predicted"` and the ids `p:<n>`.

**Compact mirror mode** (`pattern_to_text(..., compact_mirror=True)`) handles each `mirror(pa, pb, axis)`
whose `pb` is, within 0.5 mm, the reflection of `pa`. Such a `pb` is left out of `panels`. The decoder rebuilds
it with `mirror_panel` under a fixed convention. The reflection reverses the loop, so b-edge `j` corresponds to
a-edge `n-1-j`, and b-vertex `j` is the reflected end of a-edge `n-1-j`. References to `pb` in stitches and
constraints are rewritten to these canonical indices, which still works when the stored `pb` starts at a
different edge. A panel_b that is not an exact mirror image is kept explicit. The 3D placement of a rebuilt
panel uses a sagittal-plane heuristic, and `meta["placement_source"]` is set to `"mirror_heuristic"`.

**Example** (gathered skirt, `make_sample("gathered", 0)`, 314 estimated tokens):
```json
{"meta":{"units":"mm","n_panels":2,"n_stitches":1,"compact_mirror":0},
 "panels":[{"name":"band_f","verts":[[0,0],[364,0],[364,40],[0,40]],"edges":[["line"],["line"],["line"],["line"]],"roles":["seam","seam","fold","fold"]},
           {"name":"skirt_f","verts":[[0,0],[608,0],[546,416],[0,416]],"edges":[["arc",851,0,"L"],["line"],["line"],["line"]],"roles":["hem","seam","seam","fold"]}],
 "stitches":[[["skirt_f",2],["band_f",0],1]],
 "constraints":[["gather",["skirt_f",2],["band_f",0],1.5],["dimension","waist_half",364,0,"0.25*waist+10"],["fold","band_f",3],["fold","skirt_f",3]],
 "quantities":[["waist_half","edge_length",[["band_f",0]]]]}
```
The example is line-broken here for reading. The real text has no whitespace. In compact mode, a symmetric
6-panel top writes only `front_r`, `back_r` and `sleeve_r`, plus
`["mirror","front_r","front_l",[0,0],[0,1]]` and so on.

**Constraint-only target** (task `geo2con`, the E0 pilot). The input is `geometry_text()` (meta, panels and
stitches). The target is `constraints_text()`, which is `{"constraints":[...],"quantities":[...]}`. To decode
it, call `text_to_pattern(target, geometry_text=geo)`.

## 2. Robust decoding

`text_to_pattern(text)` **never raises**. It handles bad output in this order:
1. It strips code fences and leading or trailing prose.
2. When `json` fails, it cuts back to the last complete element before the first syntax error and closes the
   open brackets. This is how truncated generations are repaired.
3. It decodes panels, edges, stitches, quantities and constraints one at a time. An invalid item is skipped
   (unknown type, bad reference, gather r < 1.10, edge index out of range, edge in two seam relations), and an
   invalid edge becomes a line. Each case adds a readable `problems` entry.
4. It compares `meta.n_panels` and `n_stitches` with what is present, which flags truncation.
5. It runs `ConstraintGraph.validate_against`, which reports a stitch with no seam relation, a seam relation
   with no stitch, and so on.

The output is rejected only when no panel or no stitch survives. A rejection adds a problem starting with
`reject:`, sets `pattern.meta["rejected"]=True`, and still returns the partial objects.

## 3. Schema-constrained decoding

- `grammar_ebnf(target)` is in the XGrammar/GBNF dialect, with `target` set to `"full"` or `"constraints"`.
  It accepts exactly the canonical whitespace-free text, with integer coordinates and the ten constraint tokens.
- `json_schema(target)` is Draft 2020-12 (`prefixItems` tuples, `oneOf` over the ten constraint signatures).
  It is used for vLLM `guided_decoding`/`structured_outputs`. It is looser than the EBNF because it allows
  whitespace and arbitrary key order. `jsonschema` validates every generated text in the tests.
- `grammar_check.check(text)` is a pure-python PEG interpreter of the **same EBNF string**, so the grammar used
  on the server and the one in the tests cannot drift apart. It takes about 3 ms per garment.
- Constraining decoding only guarantees well-formed output. It never decides content. As in PatternGSL,
  residual failures are expected to be semantic (wrong refs or intent), and the solver plus SewCheck catch those.

## 4. Token budget

The table uses `estimate_tokens`, a Qwen-BPE model in which every digit is one token, a letter run costs
⌈len/5⌉ and a punctuation run costs ⌈len/2⌉. The estimate is about ±25 % and must be calibrated with the real
tokenizer (checklist item 4). Training targets leave out `grain` and `fold` (D-005, §5), so the target columns
are measured without them; the value with all ten types is in brackets. The numbers are means over 25 synthetic
garments per family:

| family | panels | full | compact | constraints only | geometry only |
|---|---|---|---|---|---|
| gathered skirt | 2 | 294 (314) | 294 | 80 (100) | 215 |
| dart skirt | 2 | 435 (483) | 435 | 119 (167) | 317 |
| half bodice + sleeve | 3 | 751 (804) | 751 | 240 (293) | 512 |
| full bodice, 3 mirror pairs | 6 | 1428 (1514) | 1018 (−29 %) | 357 (443) | 1072 |

The measured costs per element are about 22 tokens per edge (including vertex, edge token and role), about 125
per panel, about 18 per stitch and about 18 per constraint. Extrapolating to GarmentCodeData averages
(PatternGSL statistics: 11 panels, 6.9 edges per panel, 31.7 stitches) with about 46 target constraints per
garment (32 seam relations, 4 mirrors, 6 dimensions, 4 others; the ~11 grains of the earlier estimate, one per
panel, and any folds are not targets until the vocabulary freeze, D-005) gives:
- **full SGSL ≈ 3.1K tokens per garment.** About 1.7K is panels, 0.56K stitches and 0.83K constraints. GCD panel
  names are longer than the synthetic ones, so plan for 3.1–4.3K. If grain and fold are re-admitted after the
  freeze, add about 0.2K for 11 grains plus about 18 tokens per fold.
- **compact mirror ≈ 2.4K tokens.**
- the largest GCD garments (about 37 panels) come to about 10K. `data.max_length = 16384` and
  `max_target_tokens = 14000` cover this, and longer targets are dropped and counted.
- For reference: PatternGSL uses about 10K tokens per garment (it samples curve points), and AIpparel uses
  about 250 (regression heads, no constraints).

## 5. Training recipe and GPU budget

**Data** (`build_sft_jsonl`) comes from the harvest shards (CONVENTIONS §9), GCD-MM renders and captions, and
optional edit pairs.
- **Task mixture:** img2pat 0.35, txt2pat 0.15, imgtxt2pat 0.2, geo2con 0.2, edit 0.1.
- Compact mirror is used with probability 0.5, and the prompt states the mode.
- **Target types (D-005).** Targets contain only `target_type_set(cfg)`: `target_types` (null = all ten) minus
  `exclude_types` (default `[grain, fold]`). Grain and fold stay compile-time `configured` until the vocabulary
  freeze; the grammar, JSON schema and decoder still accept all ten types. `<out>.stats.json` reports
  `target_types` and `excluded_target_constraints` (counts per dropped type), and every row carries
  `meta.target_types`. Score with the same set: `constraint_pr(pred, gt, types=target_type_set(cfg))`; the
  training callback (`evaluate_generations(..., types=)`) does this from the config's `data_build` section.
- **Perturbed geo2con input (D-002).** `perturb_geometry: {enabled, seam_err_mm: [2, 10], p_stitch: 0.5,
  min_stitches: 1, vertex_noise_mm: 3, noise: uniform|gaussian, seed: 0}` (default off; CLI
  `--perturb-geometry`, `--perturb-seam-err LO HI`, `--perturb-vertex-noise`, `--perturb-p-stitch`,
  `--perturb-noise`, `--perturb-seed`). `perturb_pattern` perturbs only the geo2con **input** geometry: each
  stitch with probability `p_stitch` (at least `min_stitches`) gets a seam-length error of ±U[2, 10] mm on a
  random side (`core.synth.inject_seam_error`), then every vertex and Bezier control point gets per-coordinate
  noise within ±3 mm (uniform, or gaussian σ = 1.5 mm clipped). The seed is `sha1(seed:sample id)`, so a rebuild
  is identical. The target is built from the clean pattern; indices and topology are unchanged. Each row records
  the parameters and the applied errors in `meta.perturb_geometry` (null when off). On the synthetic families the
  perturbed input has a maximum seam residual (`solver.residuals`) above 3 mm in most garments, so ease and
  gather can no longer be read off length ratios.
- **Split hygiene** follows §6. The shard split is kept. A design that appears in several splits is moved to the
  most restrictive one. Bodies that appear in test or val are removed from the less restrictive splits (shared
  default bodies are exempt). Edit pairs that cross splits are dropped. A final audit of the written files must
  report `design_overlap = body_overlap = 0`.

**Recipe** (`configs/sft_qwen3vl_8b.yaml`):
- **Model and LoRA:** Qwen3-VL-8B-Instruct with a frozen vision tower. LoRA r = 64 and α = 128 on the
  language-model q/k/v/o/gate/up/down projections.
- **Optimisation:** lr 1e-4 with a cosine schedule and 3 % warmup. Global batch 64 (1 × 8 grad-accum × 8 GPUs).
  2 epochs, bf16, FlashAttention-2, non-reentrant gradient checkpointing, ZeRO-2. Sequences up to 16K tokens.
  Images are capped at 768 visual tokens.
- **Loss masking:** the loss covers only the assistant spans (`assistant_label_mask` on the
  `<|im_start|>assistant\n … <|im_end|>` token ids).
- **Monitoring:** every 1000 steps, 64 val samples are decoded greedily, parsed, and scored for constraint
  P/R/F1, reject rate and grammar rate, written to `constraint_eval.jsonl`.
- **Full fine-tune ablation:** `--set lora.enabled=false train.lr=1e-5 train.deepspeed=configs/deepspeed_zero3.json`.
  It is worth budgeting: PatternGSL Tab. 4 reports a 2D Chamfer of 26.8 mm for 4B LoRA against 13.6 mm for 4B
  full fine-tuning.

**Budget** on 8×H100 80GB. These are estimates; replace them with measured throughput after the first 100 steps.
- **Tokens per sample:** about 768 (image) + 250 (prompt) + 3.1K (target), plus geometry or source input for
  geo2con and edit. That averages about 5K (the budget below keeps the earlier 5.1K, which included grain).
- **Tokens per run:** 115K garments × 2 epochs × 5.1K ≈ **1.2B tokens**.
- **8B LoRA:** about 6·N·T ≈ 5.8e19 FLOP. At about 35 % MFU (≈ 2.8 PFLOP/s on 8 GPUs) that is about 6 h, or
  **6–8 h** with vision-encoder and attention overhead.
- **8B full fine-tune** (ZeRO-3): about 8·N·T ≈ 7.8e19 FLOP at about 28 % MFU, so **10–12 h**. Optimizer and
  weight states are about 131 GB, or about 16 GB per GPU.
- **4B LoRA on the same data:** about **3–4 h**.
- **Evaluation:** use vLLM with the LoRA adapter and guided decoding, not the HF generate inside the callback.
  2000 test garments × 3.3K tokens ≈ 6.6M generated tokens, which is about 10 min on 8 GPUs or under 1 h on one.

## 6. E0 pilot protocol

The pilot is `configs/sft_qwen3vl_4b_pilot.yaml`, for the go/no-go on 13 Nov. Its question: can a small VLM
state the constraint graph when it sees the garment and its geometry?
- **Data:** 10K harvested garments that have renders (`require_image`, `limit 10000`). The task is `geo2con`
  only: image + ground-truth SGSL geometry → `{"constraints","quantities"}`. Splits are design- and
  body-disjoint. The held-out set is 500 val garments.
- **Model:** Qwen3-VL-4B-Instruct, LoRA r = 32 / α = 64, lr 2e-4, 3 epochs, global batch 32, max length 12K.
  **Budget:** about 135M tokens, which is about 20–30 min on 8×H100 or about 3 h on one.
- **Evaluation:** decode the 500 garments with vLLM and the constraint grammar, then compute
  `aggregate_pr([constraint_pr(pred, gt) ...])` with the default tolerances (ease ±0.02, gather ±0.10,
  dimension ±10 mm or ±5 %, notch ±0.05, grain ±5°).
- **Targets** exclude grain and fold (D-005), so score with `types=target_type_set(cfg["data_build"])`.
  The perturbed condition (D-002) rebuilds the data with `perturb_geometry.enabled: true` into a separate output
  and retrains once; GO is judged on the clean condition.
- **GO criterion: overall constraint recall ≥ 0.80.** Report it together with precision and with per-type
  recall for `seam_equal`, `ease`, `gather`, `mirror`, `dart`, `dimension`, plus the grammar and reject rates.
  - Stitches are part of the input, so a trivial predictor that labels every stitch `seam_equal`
    (`sewable.core.seam_relations_from_stitches`) already gets part of the seam-relation recall. Also report its
    P/R on the same 500 garments and the recall on the **non-trivial types** (ease, gather, mirror, dart,
    dimension). A GO that rests only on `seam_equal` should be read as a weak GO.
  - **NO-GO:** fall back as in METHOD.md (predict stitches only, infer equality constraints).

## 7. Metrics

`constraint_pr(pred, gt)` computes per-type and micro P/R/F1 with maximum one-to-one matching:
- `seam_equal`: unordered pair of edges.
- `ease` and `gather`: ordered pair (the long or gathered side comes first) and the ratio within tolerance.
- `mirror`: unordered pair of panels.
- `dart`: legs and apex.
- `dimension`: the quantity name and the value within tolerance.
- `tangent` and `fold`: exact references.
- `notch_pair`: fractions within tolerance.
- `grain`: angle within tolerance.

Further behaviour:
- `types` restricts the scored types (default all ten). Pass `data.target_type_set(cfg)` so the score covers the
  same types as the training targets (D-005).
- `panel_map` maps predicted panel names to ground-truth names, for example from `geometry_delta`.
- Predictions with provenance `derived` or `configured` never count (§8.2).
- `solvable` is a placeholder. It is filled by `sewable.solver.solve` (late import) when
  `check_solvable=True, pred_pattern=...`.

`geometry_delta` matches panels by name and then by Hungarian on relative area, and reports the per-panel
vertex RMS in mm at the best cyclic shift. When the vertex counts differ it resamples the outlines by arc length.

## 8. Offline testing

`python scripts/build_sft_data.py --dry-run --out-dir /tmp/sft_dry` runs the whole data path on
`synth_data`. That module has 4 families covering all ten constraint types, and every graph holds within
0.1 mm under `sewable.solver.residuals`. The dry run writes shards, matplotlib panel renders, captions and edit
pairs, and it deliberately injects two split violations that the builder must repair.
`scripts/infer.py --replay raw.txt` post-processes saved generations through the same path as live inference,
including the solver. Tests: `tests/test_gen_*.py` (57 tests; torch, transformers, vllm and xgrammar are not
needed).

## 9. What must be done on the server

1. **Install the ML stack.**
   `pip install -e '.[ml,serve]' deepspeed flash-attn jsonschema` installs torch (for the cluster's CUDA),
   `transformers>=4.57` (Qwen3-VL classes), `peft`, `accelerate`, `pillow`, `vllm` (a version with Qwen3-VL
   support) and `xgrammar`.
2. **Download the weights:** `Qwen/Qwen3-VL-8B-Instruct` (about 17 GB) and `Qwen/Qwen3-VL-4B-Instruct`
   (about 9 GB).
3. **Verify the template and processor.**
   - Tokenise one SFT record and print the label mask. Only the assistant JSON plus `<|im_end|>` may be
     unmasked. Check that the Qwen3 template does not add `<think>` blocks to assistant turns.
   - Check that the processor honours `min_pixels`/`max_pixels`. If Qwen3-VL renamed them (for example to
     `size={"shortest_edge","longest_edge"}`), update `train.load_processor`; it currently falls back silently.
   - Print the module names and confirm the LoRA `target_modules` regex hits only `language_model` projections.
4. **Calibrate the token counts.** Run `token_stats(texts, model_id="Qwen/Qwen3-VL-8B-Instruct")` on 1000 real
   harvested garments, replace the estimates in §4, and adjust `data.max_length` and `max_target_tokens`.
5. **Build the data.** You need the harvest shards from agent H (`build_shards`) and access to the GCD-MM
   renders and captions (AIpparel release) or our own renders. Run
   `scripts/build_sft_data.py --shards ... --renders ... --captions ... --edits ...`, then check
   `<out>.stats.json` for `hygiene_written` = 0/0, the drop counts and the task counts. The dry-run renders are
   flat 2D panel plots: a stand-in only.
6. **Constrained decoding smoke test.**
   - Confirm that XGrammar compiles `grammar_ebnf()` with the Qwen tokenizer (`infer.xgrammar_logits_processor`).
   - Confirm the guided-decoding parameter name of the installed vLLM (`guided_decoding` vs.
     `structured_outputs`; `_vllm_guided_kwargs` tries both).
   - Measure throughput with and without the grammar.
7. **E0 pilot (§6) → decision on 13 Nov.** Archive `constraint_eval.jsonl`, the 500 decoded outputs and the
   trivial-baseline numbers.
8. **Full 8B LoRA run**, plus the full fine-tune ablation if budget allows. Evaluate on the test split with
   `generate_many(..., cfg)` using `backend: vllm` and `solve: true`, then hand the patterns to SewCheck and eval.
9. **Record versions.** Write the base model revision, adapter hash and `FORMAT_VERSION` into every output
   header. A change to the text format requires bumping `FORMAT_VERSION` and rebuilding the data.

## 10. Known issues

- `core.synth.bodice_with_sleeves` is not length-consistent: the default sleeve cap is 259.9 mm against a
  208.6 mm armhole (CORE_CHANGE_REQUESTS, agent G #1). `synth_data` replaces the sleeve with a consistent one.
- Compact mirror mode still writes the stitches and seam relations of the mirrored half. A v2 could drop
  relations that are mirror images of written ones, which would save about 15 % more on symmetric garments.
- The mirror convention above (b-edge `j` ↔ a-edge `n-1-j`) is proposed as the explicit vertex and edge
  correspondence that agent H's request #5 asks for.
