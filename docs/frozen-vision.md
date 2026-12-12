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
