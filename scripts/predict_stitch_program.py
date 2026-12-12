"""Prepare blinded image manifests, then decode each final image adapter independently."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from sewable.gen.stitch_program import ARMS, compact, prompt
from sewable.gen.train import generate_texts, load_config, load_model, load_processor


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record_json(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError("Conflicting study record")
        return
    with path.open("x") as f:
        f.write(compact(obj))


def read(path):
    return json.loads(path.read_text())


def prepare(d, holdout, out, split, n):
    """Run separately from inference. Only the two image-only fields are sent to the model."""
    manifest = read(d / "paired.json")
    if split == "test":
        if n is not None or manifest["smoke"]:
            raise ValueError("No subsetting or smoke adapters on the reserved test")
        source = holdout / "inputs.jsonl"
        saved = read(holdout / "reservation.json")
        if (
            digest(source) != saved["inputs_sha256"]
            or saved["split_sha256"] != manifest["splits"]
        ):
            raise ValueError("Changed holdout")
        count = 2000
    else:
        source = d / "geometry.val.jsonl"
        if digest(source) != manifest["val"]["geometry"]["sha256"]:
            raise ValueError("Changed validation source")
        count = manifest["sizes"]["val"] if n is None else n
        if not 1 <= count <= manifest["sizes"]["val"]:
            raise ValueError("Invalid validation size")
    cases = []
    with source.open() as f:
        for i, r in enumerate(map(json.loads, f), 1):
            if split == "val" and i > count:
                break
            if r.get("rank", i) != i or r.get("split", split) != split:
                raise ValueError("Unmatched rank or split")
            cases.append(
                {"rank": i, **{k: r[k] for k in ("design_id", "garment_id", "images")}}
            )
    if len(cases) != count or len({x["design_id"] for x in cases}) != count:
        raise ValueError("Incomplete inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "inputs.json",
        {
            "split": split,
            "cases": cases,
            "source": digest(source),
            "paired": digest(d / "paired.json"),
            "max_new_tokens": manifest["max_new_tokens"],
        },
    )


def model_input(case):
    if set(case) != {"rank", "images", "garment_id", "design_id"}:
        raise ValueError("Unexpected side information")
    (image,) = case["images"]
    return {"images": [image], "messages": prompt(image)}


def batches(cases, batch):
    if batch < 1:
        raise ValueError("Invalid batch size")
    for i in range(0, len(cases), batch):
        yield cases[i : i + batch]


def identity(group):
    return hashlib.sha256(compact([model_input(x) for x in group]).encode()).hexdigest()


def collect(out, arm, manifest):
    """Require every scheduled batch before grading. Empty model responses count as failures."""
    folder = out / arm
    protocol = read(folder / "protocol.json")
    if protocol["inputs"] != digest(out / "inputs.json") or protocol["arm"] != arm:
        raise ValueError("Different input manifest")
    outputs = []
    for g in batches(manifest["cases"], protocol["batch"]):
        rec = read(folder / f"batch_{g[0]['rank']:04d}.json")
        if (
            rec["prompts"] != identity(g)
            or rec["ranks"] != [x["rank"] for x in g]
            or len(rec["texts"]) != len(g)
            or not all(isinstance(x, str) for x in rec["texts"])
        ):
            raise ValueError("Missing or mismatched generations")
        outputs.extend(rec["texts"])
    return protocol, outputs


def predict(d, out, arm, batch):
    import torch
    from peft import PeftModel

    manifest = read(out / "inputs.json")
    cfg = load_config(d / f"{arm}.json")
    run = d / f"run_{arm}"
    if (
        manifest["paired"] != digest(d / "paired.json")
        or read(run / "train_config.json") != cfg
    ):
        raise ValueError("Unmatched model settings")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one assigned GPU")
    adapter = run / "final"
    folder = out / arm
    folder.mkdir(parents=True, exist_ok=True)
    record_json(
        folder / "protocol.json",
        {
            "arm": arm,
            "inputs": digest(out / "inputs.json"),
            "batch": batch,
            "script": digest(Path(__file__)),
            "codec": digest(Path("sewable/gen/stitch_program.py")),
            "generator": digest(Path("sewable/gen/train.py")),
            "weights": digest(adapter / "adapter_model.safetensors"),
            "adapter": digest(adapter / "adapter_config.json"),
            "config": digest(run / "train_config.json"),
            "model": cfg["model"],
            "max_new_tokens": manifest["max_new_tokens"],
        },
    )
    processor = load_processor(cfg)
    torch.cuda.set_per_process_memory_fraction(0.4)
    model = PeftModel.from_pretrained(load_model(cfg, for_training=False), str(adapter))
    model.to("cuda")
    for group in batches(manifest["cases"], batch):
        dest = folder / f"batch_{group[0]['rank']:04d}.json"
        if dest.exists():
            if read(dest)["prompts"] != identity(group):
                raise ValueError("Stale batch")
            continue
        ranks = [x["rank"] for x in group]
        print(arm, ranks, flush=True)
        start = time.monotonic()
        texts = generate_texts(
            model,
            processor,
            [model_input(x) for x in group],
            manifest["max_new_tokens"],
            batch_size=batch,
        )
        if len(texts) != len(group):
            raise ValueError("Incomplete model output")
        record_json(
            dest,
            {
                "prompts": identity(group),
                "ranks": ranks,
                "texts": texts,
                "seconds": time.monotonic() - start,
            },
        )
    collect(out, arm, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path)
    p.add_argument("out", type=Path)
    sub = p.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("holdout", type=Path)
    make.add_argument("--split", choices=["val", "test"], default="val")
    make.add_argument("--n", type=int)
    pred = sub.add_parser("predict")
    pred.add_argument("arm", choices=ARMS)
    pred.add_argument("--batch", type=int, default=2)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.dir, a.holdout, a.out, a.split, a.n)
    else:
        predict(a.dir, a.out, a.arm, a.batch)
