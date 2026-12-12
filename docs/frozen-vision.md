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
