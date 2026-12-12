"""Verify both arms and the held-out image manifest before a single-arm training run."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from localize_sleeve_damage import digest

from sewable.gen.stitch_program import ARMS, prompt
from sewable.gen.train import load_config, main, target_of, training_plan


def audit(d, holdout):
    manifest = json.loads((d / "paired.json").read_text())
    reservation = json.loads((holdout / "reservation.json").read_text())
    inputs = holdout / "inputs.jsonl"
    if (
        digest(inputs) != reservation["inputs_sha256"]
        or reservation["n"] != 2000
        or manifest["splits"] != reservation["split_sha256"]
    ):
        raise ValueError("Holdout changed")
    keys = ("design_id", "garment_id", "images")
    sets = {key: {s: set() for s in ("train", "val", "test")} for key in keys}

    def add(record, split):
        for key in keys:
            val = record[key]
            if key == "images":
                (val,) = val
            group = sets[key][split]
            if val in group:
                raise ValueError(f"Repeated {key} in {split}")
            group.add(val)

    with inputs.open() as f:
        for i, r in enumerate(map(json.loads, f), 1):
            if set(r) != {*keys, "rank"} or r["rank"] != i:
                raise ValueError("Unexpected inference input")
            add(r, "test")
    if len(sets["design_id"]["test"]) != 2000:
        raise ValueError("Incomplete holdout")
    configs = []
    for arm in ARMS:
        cfg = load_config(d / f"{arm}.json")
        for split in ("train", "val"):
            path = d / f"{arm}.{split}.jsonl"
            metrics = manifest[split][arm]
            if (
                Path(cfg["data"].pop(split)) != path
                or digest(path) != metrics["sha256"]
                or metrics["over_cap"]
                or metrics["max"] > cfg["eval"]["max_new_tokens"]
            ):
                raise ValueError("Invalid arm or token budget")
        if Path(cfg["train"].pop("output_dir")) != d / f"run_{arm}":
            raise ValueError("Unexpected model destination")
        configs.append(cfg)
    if (
        configs[0] != configs[1]
        or training_plan(configs[0], manifest["sizes"]["train"], 1)
        != manifest["training"]
    ):
        raise ValueError("Unmatched training recipes")
    if (
        digest(Path(configs[0]["model"]["id"]) / "tokenizer.json")
        != manifest["tokenizer"]
    ):
        raise ValueError("Tokenizer changed")
    for split, n in manifest["sizes"].items():
        with (
            (d / f"geometry.{split}.jsonl").open() as a,
            (d / f"program.{split}.jsonl").open() as b,
        ):
            for left, right in zip(map(json.loads, a), map(json.loads, b), strict=True):
                add(left, split)
                if left["split"] != split or left["task"] != "img2pat":
                    raise ValueError("Incorrect task or split")
                for arm, rec in zip(ARMS, (left, right), strict=True):
                    if rec["target_format"] != arm or rec["messages"] != prompt(
                        rec["images"][0], target_of(rec)
                    ):
                        raise ValueError("Prompt mismatch")
                if {
                    k: v
                    for k, v in left.items()
                    if k not in ("messages", "target_format")
                } != {
                    k: v
                    for k, v in right.items()
                    if k not in ("messages", "target_format")
                }:
                    raise ValueError("Unpaired metadata")
                g = json.loads(target_of(left))
                p = json.loads(target_of(right))
                codes = p.pop("relations")
                if (
                    g != p
                    or len(g["stitches"]) != len(codes)
                    or any(len(s) != 3 for s in g["stitches"])
                ):
                    raise ValueError("Unpaired geometry or missing relation")
        if len(sets["design_id"][split]) != n:
            raise ValueError("Wrong enrollment count")
    for key, groups in sets.items():
        for u, v in combinations(groups, 2):
            if groups[u] & groups[v]:
                raise ValueError(f"Overlapping {key} across {u} and {v}")
    print(
        "Verified paired image inputs, recipe, geometry and split disjointness",
        manifest["sizes"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path)
    p.add_argument("holdout", type=Path)
    p.add_argument("--train", choices=ARMS)
    a = p.parse_args()
    d = a.dir.resolve()
    audit(d, a.holdout.resolve())
    if a.train:
        import torch

        if torch.cuda.device_count() != 1 or (d / f"run_{a.train}").exists():
            raise ValueError("Require one visible GPU and a new output directory")
        torch.cuda.set_per_process_memory_fraction(0.70)
        result = main(d / f"{a.train}.json")
        print(json.dumps(result))
        if result["truncated_batches"]:
            raise ValueError("Training truncated targets")
