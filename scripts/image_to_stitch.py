"""Run one local image through a paired 8B adapter and the 10 mm endpoint solver."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import decode_paired_development as decoder
import project_stitch_program as projection
from predict_stitch_program import digest, model_input, read
from prepare_stitch_8b import MODEL, RECIPE, verify

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import (
    _load_images,
    load_config,
    load_model,
    load_processor,
    prompt_messages,
)

# These hashes identify the frozen paired-development adapters. Retraining can
# legitimately give other weights. Report this explicitly instead of assuming identity.
KNOWN = {
    "program": "6802a57119f22087ffdb7e2c6f115fdecea9658d73c00a650054333d6e8d978f",
    "geometry": "611c8fb4cba9e2b1485548d9f2cfaf5e231fa617454a2f48460c7d2f1d180060",
}


def inputs(image, base, adapter, arm, check_weights=False):
    from safetensors import safe_open

    if Path.cwd().resolve() != ROOT:
        raise ValueError("Run from the project root")
    if (
        arm not in ARMS
        or not image.is_file()
        or not base.is_dir()
        or not adapter.is_dir()
    ):
        raise ValueError("Expected a local image, backbone and adapter")
    cfg = load_config(RECIPE)
    if cfg["model"]["id"] != read(MODEL)["repo"]:
        raise ValueError("Different model recipe")
    cfg["model"].update(id=str(base.resolve()), attn_implementation="sdpa")
    pinned = verify(base, check_weights)
    for name in pinned["files"]:
        if not (base / name).is_file():
            raise FileNotFoundError(name)
    config = read(adapter / "adapter_config.json")
    if config.get("peft_type") != "LORA" or int(config.get("r", 0)) <= 0:
        raise ValueError("Expected a LoRA adapter")
    f = adapter / "adapter_model.safetensors"
    with safe_open(str(f), framework="pt", device="cpu") as weights:
        if not weights.keys():
            raise ValueError("Empty adapter")
    sha = digest(f)
    if any(k != arm and v == sha for k, v in KNOWN.items()):
        raise ValueError("The supplied paired adapter belongs to the other arm")
    proof = {
        "image_sha256": digest(image),
        "adapter_sha256": sha,
        "known_weights": sha == KNOWN[arm],
        "adapter_config_sha256": digest(adapter / "adapter_config.json"),
        "recipe_sha256": digest(RECIPE),
        "base_manifest_sha256": digest(MODEL),
        "base_weights_hashed": check_weights,
    }
    case = {
        "rank": 1,
        "images": [str(image.resolve())],
        "design_id": None,
        "garment_id": None,
    }
    processor = load_processor(cfg)
    prompt = model_input(case)
    template = processor.apply_chat_template(
        prompt_messages(prompt), tokenize=False, add_generation_prompt=True
    )
    images = _load_images(prompt)
    try:
        batch = processor(
            text=[template], images=images, return_tensors="pt", padding=True
        )
        if len(batch["image_grid_thw"]) != 1 or batch["input_ids"].shape[0] != 1:
            raise ValueError("Expected one input image")
        proof["input_tokens"] = int(batch["input_ids"].shape[1])
    finally:
        for img in images:
            img.close()
    return cfg, processor, case, proof


def export(dest, arm, rec, proof):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    raw = rec["raw"][0]
    text = rec["texts"][0]
    info = {
        "arm": arm,
        "proof": proof,
        "diagnostics": rec["diagnostics"][0],
        "seconds": rec["seconds"],
        "status": "incomplete",
    }
    payload = {}
    if text:
        if raw != text:
            raise ValueError("Accepted text changed")
        try:
            projection.unpack(text, arm)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            info.update(status="rejected", reason=str(exc))
        else:
            try:
                payload, report = projection.project(text, arm)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                info.update(status="projection_failed", reason=str(exc))
            else:
                info.update(status="ok", requests=report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging) / "run"
        folder.mkdir()
        (folder / "raw.txt").write_text(raw, encoding="utf8")
        if text:
            (folder / "decoded.json").write_text(text, encoding="utf8")
        for name, z in {**payload, "report.json": info}.items():
            (folder / name).write_text(
                json.dumps(z, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
    return info


def run(image, base, adapter, arm, out, check_only, check_weights):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not check_only:
        if out is None:
            raise ValueError("Specify --out for inference")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
    cfg, processor, case, proof = inputs(image, base, adapter, arm, check_weights)
    if check_only:
        return {"status": "input_checked", "arm": arm, "proof": proof}
    import torch
    from peft import PeftModel

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one assigned GPU with CUDA_VISIBLE_DEVICES")
    torch.cuda.set_per_process_memory_fraction(0.65)
    model = PeftModel.from_pretrained(
        load_model(cfg, for_training=False),
        str(adapter.resolve()),
        local_files_only=True,
    ).to("cuda")
    rec = decoder.decode_group(model, processor, [case], arm)
    decoder.checked_batch([case], arm, rec)
    if digest(image) != proof["image_sha256"]:
        raise ValueError("Input image changed during inference")
    return export(out, arm, rec, proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--adapter", type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, default="program")
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--check-only",
        action="store_true",
        help="Check files and image preprocessing on CPU without decoding",
    )
    cli.add_argument(
        "--check-weights", action="store_true", help="Also hash all backbone shards"
    )
    result = run(**vars(cli.parse_args()))
    print(json.dumps({k: v for k, v in result.items() if k != "requests"}, indent=2))
    if result["status"] not in ("ok", "input_checked"):
        raise SystemExit(2)
