"""Bind the paired image study to a pinned 8B model, without copying training data."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import (
    TURN_END,
    load_config,
    load_processor,
    make_collator,
    target_of,
    training_plan,
)

MODEL = Path("configs/stitch_8b_sha256.json")
RECIPE = Path("configs/sft_qwen3vl_8b.yaml")


def verify(model, full):
    pinned = read(MODEL)
    for name, sha in pinned["files"].items():
        if not full and name.endswith(".safetensors"):
            continue
        if digest(model / name) != sha:
            raise ValueError("Model checksum mismatch: " + name)
    shards = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    if shards != {n for n in pinned["files"] if n.endswith(".safetensors")}:
        raise ValueError("Wrong shard set")
    return pinned


def recipe(model, out, arm, smoke):
    cfg = load_config(RECIPE)
    if cfg["model"]["id"] != read(MODEL)["repo"] or arm not in ARMS:
        raise ValueError("Wrong backbone or arm")
    cfg.pop("data_build", None)
    cfg["model"].update(id=str(model), attn_implementation="sdpa")
    cfg["data"].update(
        tasks=["img2pat"],
        train=str(out / f"{arm}.train.jsonl"),
        val=str(out / f"{arm}.val.jsonl"),
    )
    cfg["train"].update(
        grad_accum=64,
        deepspeed=None,
        dataloader_num_workers=0,
        output_dir=str(out / f"run_{arm}"),
    )
    if smoke:
        cfg["train"].update(grad_accum=8, epochs=1, save_steps=16, eval_steps=16)
    cfg["eval"].update(n_generate=0, max_new_tokens=8192)
    return cfg


def make_plan(source, model, out, holdout):
    from train_stitch_program import audit

    pin = verify(model, False)
    manifest = read(source / "paired.json")
    if (
        manifest["tokenizer"] != pin["files"]["tokenizer.json"]
        or manifest["max_new_tokens"] != 8192
    ):
        raise ValueError("Tokenizer or decode budget changed")
    if manifest["sizes"] != (
        {"train": 128, "val": 32} if manifest["smoke"] else {"train": 10000, "val": 500}
    ):
        raise ValueError("Unexpected size")
    out.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        cfg = recipe(model, out, arm, manifest["smoke"])
        for split in ("train", "val"):
            name = f"{arm}.{split}.jsonl"
            src = source / name
            dest = out / name
            if not dest.exists():
                dest.symlink_to(src)
            if not dest.is_symlink() or dest.resolve() != src.resolve():
                raise ValueError("Changed training input")
        record_json(out / f"{arm}.json", cfg)
    manifest.update(
        base_config=digest(RECIPE),
        paired_source=digest(source / "paired.json"),
        model_lock=digest(MODEL),
        preparation=digest(Path(__file__)),
        training=training_plan(cfg, manifest["sizes"]["train"], 1),
    )
    record_json(out / "paired.json", manifest)
    audit(out, holdout)
    return manifest


def validate_inputs(out, manifest):
    """Exercise real image tokenization and masking on training rows only."""
    cfg = load_config(out / "program.json")
    processor = load_processor(cfg)
    tok = processor.tokenizer
    collate = make_collator(processor, cfg["data"]["max_length"])
    longest = manifest["train"]["program"]["max"]
    stats = []
    with (
        (out / "geometry.train.jsonl").open() as a,
        (out / "program.train.jsonl").open() as b,
    ):
        for i, (left, right) in enumerate(
            zip(map(json.loads, a), map(json.loads, b), strict=True), 1
        ):
            size = len(tok.encode(target_of(right), add_special_tokens=False))
            if i > 1 and size != longest:
                continue
            prefix = None
            for arm, row in zip(ARMS, (left, right), strict=True):
                batch = collate([row])
                labels = batch["labels"][0].tolist()
                answer = [x for x in labels if x >= 0]
                if (
                    not answer
                    or tok.decode(answer, skip_special_tokens=False)
                    != target_of(row) + TURN_END
                ):
                    raise ValueError("Assistant labels do not recover the exact target")
                ids = batch["input_ids"][0, : labels.index(answer[0])].tolist()
                if prefix is not None and prefix != ids:
                    raise ValueError("Model-visible prompt changed")
                prefix = ids
                stats.append(
                    {
                        "rank": i,
                        "arm": arm,
                        "sequence": len(labels),
                        "answer": len(answer),
                        "prefix": len(ids),
                    }
                )
            if size == longest:
                break
        else:
            raise ValueError("Maximum token count changed")
    if collate.stats["truncated"]:
        raise ValueError("Truncated input")
    record_json(out / "processor_check.json", stats)
    print("Processor check", stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--full-weights", action="store_true")
    args = p.parse_args()
    model, root, out = (x.resolve() for x in (args.model, args.root, args.out))
    if args.full_weights:
        verify(model, True)
    for name in ("smoke", "paired"):
        folder = out / name
        manifest = make_plan(root / name, model, folder, root / "holdout")
        validate_inputs(folder, manifest)
        print(name, manifest["training"])
    if args.full_weights:
        record_json(
            out / "verified.json",
            {
                "lock": digest(MODEL),
                "paired": digest(out / "paired/paired.json"),
                "smoke": digest(out / "smoke/paired.json"),
            },
        )
        print("All weights and paired inputs verified")
