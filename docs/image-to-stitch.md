# From one image to a projected garment

The [entry point](../scripts/image_to_stitch.py) calls the paired 8B development decoder on **one local image**. It needs neither a design ID nor a target, reference program, validation manifest or training directory. The image and fixed prompt enter the model. It chooses panels, edge shapes and partners. With the Program adapter it also chooses an instruction for each pair. The CPU solver then adjusts the coordinates. No target is used to select or retry an output.

## Files and environment

Start in the repository root. Provide a local Qwen3-VL-8B-Instruct directory matching the [pinned files](../configs/stitch_8b_sha256.json) and a PEFT LoRA directory containing `adapter_model.safetensors` and `adapter_config.json`. The repository contains no pretrained weights or private images. Use a paired training run's `paired/run_program/final` or `paired/run_geometry/final` directory. The recorded environment has PyTorch 2.5.1+cu121, Transformers 4.57.6, PEFT 0.17.1, Pillow 12.3.0 and safetensors 0.8.0. Use the project's numerical environment including SciPy, NumPy, PyYAML and regex.

Set `BASE`, `PROGRAM`, `GEOMETRY` and `IMAGE` to those local paths. Supply your own image or an authorized local research image. Put `OUT` in a private directory with a new subdirectory for each run. Keep private inputs and outputs off Git. For the example below, `GPU` must identify one device assigned to the run.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/image_to_stitch.py "$IMAGE" --base "$BASE" --adapter "$PROGRAM" --check-only

CUDA_VISIBLE_DEVICES="$GPU" python -B scripts/image_to_stitch.py "$IMAGE" \
  --base "$BASE" --adapter "$PROGRAM" --arm program --out "$OUT/program"
CUDA_VISIBLE_DEVICES="$GPU" python -B scripts/image_to_stitch.py "$IMAGE" \
  --base "$BASE" --adapter "$GEOMETRY" --arm geometry --out "$OUT/geometry"
```

The CPU check verifies the model inventory, checksums the non-weight files, opens the adapter, hashes its weights and configuration, constructs the prompt and preprocesses the image. Use `--check-weights` to hash all backbone shards as well. Known development adapter weights requested under the wrong arm raise an error. For a new fit, `known_weights` is false. Verify the arm against the training run. A CPU input check cannot establish that every parameter will load on the GPU.

## Inspect the result

Read `report.json` first. A successful export has status `ok`. Both arms keep `raw.txt`, the accepted `decoded.json`, the initial `raw.pattern.json`, and the equality projection with its constraints. Program additionally exports `predicted.pattern.json` and `predicted.constraints.json`. These pair the solved coordinates with directed requests. Check `max_l1_mm`, the per-stitch residuals in mm and `exported_within_3mm`. Rejected or incomplete model outputs and handled solver failures retain their diagnostics and raw output with exit code 2. Never count them as successful designs.

```bash
python -B -m sewable.cli check "$OUT/program/predicted.pattern.json"
```

An export can satisfy its own commands while missing a target stitch. It has no independent target grade. Greedy decoding uses the original 8,192-token cap, grammar and prompt. Batch size one can change floating-point decisions from the batch-of-eight study. Do not use this convenience command to continue or replace the reserved paired test. For a CPU example without weights use the [synthetic seam replay](stitch-program-replay.md).

## Optional integration test

Point the three environment variables below at the same inputs. These tests use a gray image and force known tokens for a synthetic curved sleeve through the real processor, generation wrapper, grammar checks, solver and file exporter. No model inference or test image is needed. A missing environment variable skips the corresponding local integration test.

```bash
STITCH_BASE="$BASE" STITCH_PROGRAM="$PROGRAM" STITCH_GEOMETRY="$GEOMETRY" \
  PYTHONPATH="$PWD:$PWD/scripts" python -B -m pytest -q -p no:cacheprovider tests/test_image_processor_integration.py
```
