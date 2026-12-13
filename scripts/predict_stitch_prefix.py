"""Replay the same eight pilot images with the frozen adapters and prefix masks."""

import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel
from predict_stitch_program import (
    batches,
    collect,
    digest,
    identity,
    model_input,
    read,
    record_json,
)
from seam_fragments import signature
from stitch_greedy import Greedy
from transformers import LogitsProcessorList

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import generate_texts, load_config, load_model, load_processor


def run(study, audit, out, arm):
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Expected one assigned GPU and private output")
    proof = read(audit / "done.json")
    if (
        proof["source"] != digest(audit / "protocol.json")
        or proof["counts"]["train"]["pairs"] != 10000
        or proof["counts"]["val"]["pairs"] != 500
    ):
        raise ValueError("Incomplete target replay")
    check = read(audit / "protocol.json")
    if check["helpers"] != signature(check["helpers"]):
        raise ValueError("Changed recognizer")
    original = study / "validation8"
    inputs = read(original / "inputs.json")
    smoke = study / "smoke"
    if (
        inputs["split"] != "val"
        or len(inputs["cases"]) != 8
        or inputs["paired"] != digest(smoke / "paired.json")
        or not read(smoke / "paired.json")["smoke"]
        or inputs["max_new_tokens"] != 8192
    ):
        raise ValueError("Development pilot only")
    old, _ = collect(original, arm, inputs)
    cfg = load_config(smoke / f"{arm}.json")
    root = smoke / f"run_{arm}"
    adapter = root / "final"
    if (
        old["model"] != cfg["model"]
        or old["batch"] != 2
        or read(root / "train_config.json") != cfg
        or old["config"] != digest(root / "train_config.json")
        or old["weights"] != digest(adapter / "adapter_model.safetensors")
        or old["adapter"] != digest(adapter / "adapter_config.json")
        or old["script"]
        != digest(Path(__file__).with_name("predict_stitch_program.py"))
        or old["codec"] != digest(Path("sewable/gen/stitch_program.py"))
        or old["generator"] != digest(Path("sewable/gen/train.py"))
    ):
        raise ValueError("Changed pilot")
    model_dir = Path(old["model"]["id"])
    if model_dir.name != "Qwen3-VL-8B-Instruct" or check["models"]["8b"][
        "tokenizer"
    ] != digest(model_dir / "tokenizer.json"):
        raise ValueError("Wrong tokenizer")
    folder = out / arm
    folder.mkdir(parents=True, exist_ok=True)
    record_json(out / "inputs.json", inputs)
    if digest(out / "inputs.json") != old["inputs"]:
        raise ValueError("Manifest changed")
    record_json(
        folder / "protocol.json",
        {
            **old,
            "base_script": old["script"],
            "script": digest(Path(__file__)),
            "helpers": signature(("stitch_greedy", "stitch_prefix")),
            "audit": digest(audit / "done.json"),
        },
    )
    processor = load_processor(cfg)
    torch.cuda.set_per_process_memory_fraction(0.4)
    model = PeftModel.from_pretrained(load_model(cfg, for_training=False), str(adapter))
    model.to("cuda")
    for group in batches(inputs["cases"], old["batch"]):
        ranks = [x["rank"] for x in group]
        path = folder / f"batch_{ranks[0]:04d}.json"
        if path.exists():
            if read(path)["prompts"] != identity(group) or read(path)["ranks"] != ranks:
                raise ValueError("Different previous batch")
            continue
        guard = Greedy(processor.tokenizer, arm, len(group))
        start = time.monotonic()
        texts = generate_texts(
            model,
            processor,
            [model_input(x) for x in group],
            inputs["max_new_tokens"],
            logits_processor=LogitsProcessorList([guard]),
            batch_size=len(group),
        )
        stats = guard.diagnostics(texts)
        record_json(
            path,
            {
                "prompts": identity(group),
                "ranks": ranks,
                "texts": [
                    t if z["complete"] else ""
                    for t, z in zip(texts, stats, strict=True)
                ],
                "raw": texts,
                "diagnostics": stats,
                "seconds": time.monotonic() - start,
            },
        )
        print(
            arm,
            ranks[0],
            [
                (z["tokens"], z["phase"], z["dead_end"], sum(z["changes"].values()))
                for z in stats
            ],
            flush=True,
        )
    collect(out, arm, inputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "audit", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("arm", choices=ARMS)
    run(**vars(ap.parse_args()))
