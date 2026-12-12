"""Run the frozen relation predictor on archived image-generated free-form patterns."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import yaml
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json

from sewable.gen.data import build_messages
from sewable.gen.schema import geometry_text, text_to_pattern
from sewable.gen.train import generate_texts, load_config, load_model, load_processor

ARCHIVE = "8b18a22c06de13159df0f2213020e52461004de4c3e7328a171891d6e1804d5d"
PILOT = [*range(1, 13), 53, 291]


def prepare(root, ranks):
    records = root / "sft/geomonly/sft.test.jsonl"
    output = root / "pilot4b/geomonly/raw.jsonl"
    if digest(output) != ARCHIVE:
        raise ValueError("Unrecognized image predictions")
    items = []
    with records.open() as f, output.open() as g:
        for rank, (source, generated) in enumerate(zip(f, g, strict=True), 1):
            if rank not in ranks:
                continue
            a, b = json.loads(source), json.loads(generated)
            (image,) = a["images"]
            if (
                a["id"] != b["id"]
                or b["garment_id"] != a["garment_id"]
                or a["task"] != "img2pat"
                or a["target_format"] != "geometry_only"
                or a["split"] != "test"
                or "geometry_text" in a
                or a["messages"][:2] != build_messages("img2pat", image=image)
            ):
                raise ValueError(f"Unexpected generation input at {rank}")
            panel, _, issues = text_to_pattern(b["text"])
            item = {
                "rank": rank,
                "id": a["id"],
                "garment_id": a["garment_id"],
                "images": [image],
                "raw": b["text"],
                "issues": issues,
            }
            if not panel.meta["rejected"]:
                geom = geometry_text(panel, include_placement=True, stitch_lengths=True)
                item.update(
                    geometry_text=geom,
                    messages=build_messages("geo2con", image=image, geometry=geom),
                )
            items.append(item)
    if [i["rank"] for i in items] != ranks:
        raise ValueError("Incomplete generation cohort")
    return items


def run(a):
    import torch
    from peft import PeftModel

    ranks = list(range(1, 454)) if a.all else PILOT
    items = prepare(a.root, ranks)
    ref = json.loads((a.root / "gen_v2_val/clean/batch_protocol.json").read_text())
    adapter = Path(ref["adapter"])
    cfg_path = Path("configs/sft_qwen3vl_4b_gen_v2.yaml")
    original = subprocess.check_output(
        ["git", "show", f"{ref['revision']}:{cfg_path.as_posix()}"]
    )
    if (
        digest(adapter / "adapter_model.safetensors") != ref["adapter_sha256"]
        or digest(adapter / "adapter_config.json") != ref["adapter_config_sha256"]
        or hashlib.sha256(original).hexdigest() != ref["config_sha256"]
        or yaml.safe_load(original) != yaml.safe_load(cfg_path.read_bytes())
    ):
        raise ValueError("Frozen predictor changed")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ranks": ranks,
            "archive": ARCHIVE,
            "adapter": ref["adapter_sha256"],
            "config": ref["config_sha256"],
            "current_yaml": digest(cfg_path),
            "config_revision": ref["revision"],
            "source": digest(a.root / "sft/geomonly/sft.test.jsonl"),
            "script": digest(Path(__file__)),
            "batch": a.batch,
            "max_new_tokens": 4096,
        },
    )
    todo = []
    for item in items:
        path = a.out / f"case_{item['rank']:03d}.json"
        if path.exists():
            stored = json.loads(path.read_text())
            if any(stored[k] != v for k, v in item.items()) or "response" not in stored:
                raise ValueError("Incompatible earlier run")
        elif "messages" not in item:
            record_json(path, dict(item, response=None))
        else:
            todo.append(item)
    if not todo:
        return
    cfg = load_config(cfg_path)
    processor = load_processor(cfg)
    model = PeftModel.from_pretrained(load_model(cfg, for_training=False), str(adapter))
    torch.cuda.set_per_process_memory_fraction(0.38)
    model.to("cuda")
    for i in range(0, len(todo), a.batch):
        group = todo[i : i + a.batch]
        print("predicting", [x["rank"] for x in group], flush=True)
        prompts = [{"images": x["images"], "messages": x["messages"]} for x in group]
        responses = generate_texts(model, processor, prompts, 4096, batch_size=a.batch)
        for item, response in zip(group, responses, strict=True):
            record_json(
                a.out / f"case_{item['rank']:03d}.json", dict(item, response=response)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--all", action="store_true")
    run(p.parse_args())
