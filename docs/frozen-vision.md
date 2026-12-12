# Testing visual evidence for topology

The first 128 training images and first 128 validation images from the frozen paired development manifests form this retrieval pilot. It tests whether stronger image features distinguish the correct structure when it is present in the candidate bank. It cannot generate a topology or demonstrate coverage beyond the bank.

[Learning Sewing Patterns via Latent Flow Matching of Implicit Fields, Section 4.1](https://arxiv.org/html/2601.17740v1) combines pixel-level and semantic image features in its conditional model. We isolate image evidence with a smaller comparison on the local Qwen3-VL-4B-Instruct vision tower. The model receives a single 256 × 256 RGB render after white compositing. It produces an 8 × 8 array of merged visual tokens. We store four quadrant means in private storage. Each quadrant pools 16 positions. We compare the original 12 × 12 cell statistics, the global mean, the four concatenated quadrant means and an equal-weight average of the original and quadrant cosine scores. Every representation is standardized using training statistics, clipped at five standard deviations and normalized before comparison. No model is fine-tuned for this probe.

All images must match the aggregate byte digest of their original ordered feature block. We seal the top eight training indices per query before grading. Replacing each query's ranking with the preceding query's ranking, wrapping around at the first query, tests whether matching depends on the image. We measure panel count, the sorted multiset of edge counts, and exact graphs under cyclic boundary reindexing and panel renaming. A hit anywhere in a list is candidate recall. The first candidate is the only ordinary single-selection result.

## Pilot

Only 34 of 128 validation topologies occur in this training subset. The [retrieval table](../reports/vision_probe_summary_128.csv) gives these results.

| Input | Correct panel count at 1 | Exact at 1 | Exact among 8 | Exact at 1 after shifting |
|---|---:|---:|---:|---:|
| Cell features | 29 | 6 | 14 | 1 |
| Global vision | 43 | 11 | 23 | 0 |
| Quadrants | 47 | 12 | 22 | 0 |
| Fusion | 38 | 8 | 19 | 1 |

The [paired comparison](../reports/vision_probe_contrasts_128.csv) of quadrants against cells gained six exact first choices and lost none. The limited support and multiple comparisons make this a screening result. We are repeating the four frozen comparisons with the 10,000-training-image bank and the full 500 development inputs. A model using a new image representation will still have to generate its own contours and pairs.

## Reproduction

Use the server environment with the local model and the [original image features](image-incidence-study.md). Run with one CPU thread, GPU access disabled and offline model loading. The pilot blocks are verified and reused during the larger run.

```bash
set -e
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$OUT/vision_probe"
for part in pilot full; do
  flag=""
  if [ "$part" = pilot ]; then flag=--pilot; fi
  nice -n19 python -B scripts/extract_frozen_vision.py "$PAIR" "$FEATURES" "$HOME/models/Qwen3-VL-4B-Instruct" "$root/features" $flag
  nice -n19 python -B scripts/probe_frozen_vision.py "$PAIR" "$FEATURES" "$root/features" "$root/$part" $flag
done
```

## Feeding the free generator

The original 1,440-dimensional input width is held fixed. We standardize the 10,240 quadrant channels with training statistics, clip to five standard deviations and multiply by a fixed Gaussian matrix with seed 1213 and entries of variance 1/1,440. The generator then applies its usual normalization. This preserves the trainable parameter count. The cost of a frozen pretrained vision tower is additional. We record source hashes, training statistics digests and projection matrix digest. Raw feature arrays and individual rankings stay on the research server.

The [projected pilot](../reports/projected_vision_summary_128.csv) had 11 first-choice exact hits, compared with 12 before projection, six for cell features and one when shifting projected queries. Recall among eight candidates was 23, 22, 14 and two respectively. See [paired results](../reports/projected_vision_contrasts_128.csv). The 128-design training runs used the original six epochs, batch orders, geometry arrays and training labels. On the first 32 validation images, [both new generators](../reports/projected_generation_32.csv) exhausted the action limit on every input with or without the legal mask. The original cell models also exhausted the limit for all 32 with the mask. This verifies that the same training and scoring path can be executed. These runs give no evidence of successful free generation.

The full development comparison proceeds only when projected first-choice exact topology counts exceed both cell and shifted-query counts on 500 validation designs. This criterion selects a research direction. The validation data are used for model development. The 2,000-input test is separate.

```bash
set -e
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--pilot); fi
  v="$root/projected/$part"
  python -B scripts/project_frozen_vision.py "$PAIR" "$FEATURES" "$root/features" "$v/features" "${flag[@]}"
  python -B scripts/check_projected_vision.py "$PAIR" "$v/features" "$root/$part" "$v/check" "${flag[@]}"
  if [[ "$part" == full ]]; then
    python -B -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["advance"] else 1)' "$v/check/decision.json" || break
  fi
  python -B scripts/prepare_anonymous.py "$PAIR" "$v/features" "$v/data" "${flag[@]}"
  python -B scripts/train_anonymous.py "$v/features" "$v/data" "$v/fit"
  python -B scripts/predict_anonymous.py "$v/features" "$v/data" "$v/fit" "$v/pred"
  if [[ "$part" == full ]]; then
    python -B scripts/score_anonymous.py "$PAIR" "$REF" "$v/pred" "$v/score" --first
  fi
  python -B scripts/score_anonymous.py "$PAIR" "$REF" "$v/pred" "$v/score"
done
```

## Full development retrieval

The [original-width retrieval](../reports/vision_probe_summary_500.csv) and [fixed-width comparison](../reports/projected_vision_summary_500.csv) cover 10,000 training images and 500 validation queries. The training bank contains exact structures for 389 queries. Full quadrant features and their fixed-width projection each give 135 correct first choices. This count exceeds the 104 cell hits and zero shifted projected hits, triggering the predeclared generation experiment. The [projected comparison](../reports/projected_vision_contrasts_500.csv) gained 47 exact designs and lost 16 against cells (+6.2 percentage points, paired 95% bootstrap interval 3.2 to 9.4). See also the [unprojected comparisons](../reports/vision_probe_contrasts_500.csv).

| Descriptor | Exact first | Exact among eight | Oriented first | Oriented among eight | Unseen oriented first | Unseen oriented among eight |
|---|---:|---:|---:|---:|---:|---:|
| Cells | 104 | 188 | 180 | 258 | 5 | 11 |
| Quadrants | 135 | 237 | 226 | 310 | 5 | 19 |
| Projected | 135 | 228 | 230 | 301 | 4 | 18 |
| Shifted projected | 0 | 1 | 2 | 5 | 0 | 1 |

The [ordered-seam audit](../reports/vision_order_500.csv) removes unstitched edges, preserves isolated panels, and compares cyclic order, partners and direction as in the [sewing sequence study](port-stream.md). Of 111 exact structures absent from training, 106 have a training example with both counts, 49 have a matching oriented sewing graph and 48 also have matching free runs. No ranking of this bank can recover the other 62 oriented structures. Among those 111 inputs, projected features gained three oriented first choices and lost four compared with cells. Among eight candidates they gained eight and lost one. The [paired differences](../reports/vision_order_paired_500.csv) are exploratory. Availability among eight requires a reference to score. We never select a prediction with this criterion.

With the directories above, run the additional audit after each projected retrieval check. The training of the generators takes no input from this audit.

```bash
python -B scripts/audit_vision_order.py "$PAIR" "$root/$part" "$v/features" "$v/check" "$root/order/$part" "${flag[@]}"
```

## Free generation with projected images

We checked the paired training data bytewise. Shape arrays, measured targets and program targets all match across the two feature treatments. The model, seed, number of epochs, batch size and per-epoch order digests must also agree. Both models generate edges and partners from the image with the legal mask. The geometry arm here uses auxiliary relations calculated from training lengths, as in the [anonymous generation experiment](anonymous-pattern-study.md). The program arm receives training declarations. These heads differ from the later vertex-only ablation.

| Features and supervision | Valid / 500 | Correct counts | Oriented | Exact | Unseen oriented / 111 | New order correct / 62 |
|---|---:|---:|---:|---:|---:|---:|
| Cells, measured | 493 | 225 | 216 | 132 | 5 | 0 |
| Projected, measured | 499 | 272 | 258 | 156 | 8 | 0 |
| Cells, program | 498 | 232 | 221 | 131 | 8 | 0 |
| Projected, program | 495 | 261 | 247 | 154 | 10 | 1 |

The [generated structures](../reports/generated_vision_500.csv) show that image features improve exact matches for designs with training support. On the program arm, projection gained 36 exact matches and lost 13 (+4.6 percentage points, 95% design bootstrap interval 2.0 to 7.4). On the measured arm the change was +4.8 points (1.8 to 8.0). The [paired difference](../reports/generated_vision_paired_500.csv) between program and measured supervision using projected features was −0.4 points (−2.8 to 2.0). This comparison measures structural agreement before solving.

None of the four arms produced any exact matches on the 111 unseen designs. Among the 62 with no training example of the target directed sewing order, the projected program arm emitted 38 orders outside training. One matched its target orientation and free runs but missed the subdivision. Two other designs had the right panel and seam counts. All remaining 59 had wrong counts or failed generation. Producing novel graphs alone does not demonstrate control of a requested design.

For each pilot and full run, use the cell data, fit and prediction directories from the corresponding original anonymous experiment. The pilot uses the first 32 validation inputs and a 128-image training inventory.

```bash
python -B scripts/audit_generated_vision.py "$PAIR" "$FEATURES" "$CELL_DATA" "$CELL_FIT" "$CELL_PRED" "$v" "$v/check" "$root/generated/$part" "${flag[@]}"
```

## Do the structural gains survive independent sewing checks?

We reconstituted the two score tables from per-design records for the original serial models. Keep grammar masking, training targets and the local endpoint solver fixed and substitute projected features for the cell descriptors. The geometry-supervised arm also has an auxiliary head trained on measured targets. Here both drawing arms use the program head for projection. This experiment is distinct from the [shared-vertex transfer](reachable-vertex.md#transfer-to-projected-image-features).

| Training | Features | Parsed | Exact | Complete | Independent T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Measured | Cells | 493 | 132 | 145 | 45 | 29 | 16 | .6689 | .6558 |
| Measured | Projected | 499 | 156 | 170 | 38 | 27 | 13 | .7145 | .6950 |
| Program | Cells | 498 | 131 | 147 | 36 | 24 | 14 | .6791 | .6671 |
| Program | Projected | 495 | 154 | 176 | 41 | 30 | 13 | .7118 | .6968 |

The [paired comparisons](../reports/serial_vision_verification_paired_500.csv) on program-supervised drawings gained 51 complete correspondences and lost 22 (+5.8 percentage points, 95% bootstrap interval 2.4 to 9.2). Independent verification gained 14 and lost eight (+1.2 points, −0.6 to 3.2). Mean IoU increased by 0.03270 (0.02119 to 0.04432) and F1 by 0.02971 (0.01003 to 0.04982). On measured-supervised drawings verification gained seven and lost nine. None of the four conditions verified any of the 111 unseen structures. Better visual input improved drawing fidelity without clear evidence of higher verification.

See [legal paired outcomes](../reports/serial_vision_verification_500.csv), [all projected scores](../reports/projected_serial_500.csv) and [within-model contrasts](../reports/projected_serial_paired_500.csv). To reproduce, use the original serial predictions and scores from the [anonymous study](anonymous-pattern-study.md) and the projected model above.

```bash
for flag in --first ""; do
  python -B scripts/compare_serial_vision.py "$CELL_PRED" "$CELL_SCORE" "$root/projected/full/pred" "$root/projected/full/score" "$root/paired_vision" $flag
done
```

## Pure geometry control under the local solver

The additional [pure geometry model](../reports/projected_plain_500.csv) trains without a relation loss. Train and predict as in the [transfer study](reachable-vertex.md#transfer-to-projected-image-features). The plain model produces 498 valid drawings and two action-limit failures. The program-supervised generator produces 495 valid drawings. All 500 contribute to each rate. For the plain drawings the learned cross-policy outputs come from replaying the generated action paths through separately supervised networks. Only raw and equality projection on the plain model avoid any learned operation readout.

| Drawing | Policy | Complete | Independent T2 | Strict T2 | Stable and cuttable | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Plain | Raw | 172 | 0 | 0 | 0 | .7191 | .6938 |
| Plain | Equal | 172 | 46 | 32 | 30 | .7182 | .6914 |
| Plain | Program | 172 | 52 | 37 | 34 | .7192 | .6929 |
| Program | Raw | 176 | 0 | 0 | 0 | .7121 | .6936 |
| Program | Equal | 176 | 40 | 30 | 28 | .7108 | .6986 |
| Program | Program | 176 | 41 | 33 | 30 | .7118 | .6968 |

The [paired differences](../reports/projected_plain_paired_500.csv) give 41 T2 gains and zero losses for the program system against raw plain generation. Against plain generation with equal projection there are 11 gains and 16 losses (−1.0 percentage point, 95% interval −3.0 to 1.0). Stable and cuttable results gain nine and lose nine. This check requires complete coverage, directed tolerances, passing cut geometry and unchanged correspondence. Verification additionally requires T2. A positive comparison with untouched geometry is insufficient to attribute a gain to learned rules.

```bash
for flag in --first ""; do
  python -B scripts/score_serial_plain.py "$PAIR" "$REF" "$root/projected/full/pred" "$root/projected/full/score" "$Q/full/plain_pred" "$Q/full/plain_score" $flag
done
```
