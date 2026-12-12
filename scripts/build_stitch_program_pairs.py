"""Create two image-only training arms from the same frozen clean records on the server."""

import argparse
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path

from sewable.gen.stitch_program import ARMS, compact, decode, prompt, targets
from sewable.gen.train import load_config, training_plan

CONFIG = Path("configs/sft_qwen3vl_4b_geomonly.yaml")


def selected(path, eligible, n, smoke):
    """Choose one source per design. Pilot runs only read a prefix."""
    chosen = {}
    heap = []
    seen = set()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            rec = json.loads(line)
            key = rec["design_id"]
            if key not in eligible:
                raise ValueError("Design absent from frozen split")
            if key in seen:
                continue
            seen.add(key)
            weight = int.from_bytes(
                hashlib.sha256(("stitch-v1/" + str(key)).encode()).digest(), "big"
            )
            if len(heap) == n:
                if weight >= -heap[0][0]:
                    continue
                _, old = heapq.heappop(heap)
                del chosen[old]
            heapq.heappush(heap, (-weight, key))
            chosen[key] = rec
            if len(chosen) == n and smoke:
                break
    if len(chosen) < n:
        raise ValueError("Insufficient designs")

    def order(k):
        return hashlib.sha256(("stitch-v1/" + str(k)).encode()).digest()

    return [chosen[k] for k in sorted(chosen, key=order)[:n]], h.hexdigest()


def build(root, out, smoke):
    from tokenizers import Tokenizer

    cfg = load_config(CONFIG)
    model = Path(cfg["model"]["id"])
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    split_file = root / "shards_full/splits.json"
    splits = json.loads(split_file.read_bytes())["splits"]
    ids = {s: set(splits[s]["designs"]) for s in ("train", "val", "test")}
    if sum(map(len, ids.values())) != len(set.union(*ids.values())):
        raise ValueError("Split overlap")
    sizes = {"train": 128, "val": 32} if smoke else {"train": 10000, "val": 500}
    manifest = {
        "smoke": smoke,
        "sizes": sizes,
        "splits": hashlib.sha256(split_file.read_bytes()).hexdigest(),
        "base_config": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "tokenizer": hashlib.sha256(
            (model / "tokenizer.json").read_bytes()
        ).hexdigest(),
        "max_new_tokens": 8192,
    }
    out.mkdir(parents=True, exist_ok=False)
    for split, n in sizes.items():
        records, source = selected(
            root / f"sft/freeze_v2_len/sft.{split}.jsonl", ids[split], n, smoke
        )
        lengths = {arm: [] for arm in ARMS}
        pairs = []
        excluded = Counter()
        for x in records:
            if x["split"] != split:
                raise ValueError("Incorrect split")
            (image,) = x["images"]
            texts = targets(x, excluded=excluded)
            if not texts["program"].startswith(texts["geometry"][:-1]):
                raise ValueError("Geometry prefix changed")
            outputs = {}
            for arm, text in texts.items():
                if decode(text, arm)[0] != texts["geometry"]:
                    raise ValueError("Round-trip changed geometry")
                lengths[arm].append(len(tok.encode(text, add_special_tokens=False).ids))
                outputs[arm] = {
                    k: x[k]
                    for k in (
                        "id",
                        "design_id",
                        "body_id",
                        "garment_id",
                        "images",
                        "split",
                    )
                }
                outputs[arm].update(
                    task="img2pat", messages=prompt(image, text), target_format=arm
                )
            if (
                outputs["geometry"]["messages"][:-1]
                != outputs["program"]["messages"][:-1]
            ):
                raise ValueError("Different image or prompt")
            pairs.append(outputs)
            if len(pairs) % 250 == 0:
                print(split, len(pairs), flush=True)
        manifest[split] = {"source_prefix_sha256" if smoke else "source_sha256": source}
        manifest[split]["unstitched_relations"] = dict(excluded)
        for arm, values in lengths.items():
            data = out / f"{arm}.{split}.jsonl"
            with data.open("x") as f:
                for pair in pairs:
                    f.write(compact(pair[arm]) + "\n")
            manifest[split][arm] = {
                "max": max(values),
                "total": sum(values),
                "over_cap": sum(x > manifest["max_new_tokens"] for x in values),
                "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            }
    for arm in ARMS:
        plan = load_config(CONFIG)
        plan.pop("data_build", None)
        plan["data"].update(
            train=str(out / f"{arm}.train.jsonl"), val=str(out / f"{arm}.val.jsonl")
        )
        plan["train"].update(
            output_dir=str(out / f"run_{arm}"), dataloader_num_workers=0
        )
        plan["eval"].update(n_generate=0, max_new_tokens=manifest["max_new_tokens"])
        if smoke:
            plan["train"].update(epochs=1, grad_accum=8, save_steps=16, eval_steps=16)
        manifest["training"] = training_plan(plan, sizes["train"], world_size=1)
        (out / f"{arm}.json").write_text(json.dumps(plan, indent=2))
    (out / "paired.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    build(a.root.resolve(), a.out.resolve(), a.smoke)
