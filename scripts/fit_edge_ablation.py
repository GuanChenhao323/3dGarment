"""Validation-only crossed order/rule ablation. Reuse the image experiment training recipe."""

import argparse
import json
from pathlib import Path

from edge_program import ARMS, ORDERS, compile_text, encode, prompt
from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import compact
from sewable.gen.train import load_config, main, target_of, training_plan


def config(source, folder, arm):
    cfg = load_config(source / f"{arm}.json")
    cfg["train"]["output_dir"] = str(folder / f"run_{arm}")
    for split in ("train", "val"):
        cfg["data"][split] = str(folder / f"{arm}.{split}.jsonl")
    return cfg


def build(source, holdout, audit_path, out):
    from train_stitch_program import audit

    audit(source, holdout)
    study = read(source / "paired.json")
    proto = read(audit_path / "protocol.json")
    if (
        digest(source / "paired.json") != proto["paired"]
        or digest(Path(__file__).with_name("edge_program.py")) != proto["codec"]
    ):
        raise ValueError("Use the audited source and codec")
    out.mkdir(exist_ok=False, parents=True)
    result = {
        "source": proto["paired"],
        "codec": proto["codec"],
        "script": digest(Path(__file__)),
        "sizes": study["sizes"],
        "training": study["training"],
        "smoke": study["smoke"],
        "artifacts": {},
    }
    for order in ORDERS:
        folder = out / order
        folder.mkdir()
        for arm in ARMS:
            plan = config(source, folder, arm)
            if training_plan(plan, study["sizes"]["train"], 1) != study["training"]:
                raise ValueError("Different budget")
            cfg = folder / f"{arm}.json"
            record_json(cfg, plan)
            result["artifacts"][str(cfg.relative_to(out))] = digest(cfg)
            for split in ("train", "val"):
                path = folder / f"{arm}.{split}.jsonl"
                with (source / path.name).open() as f, path.open("x") as dst:
                    for i, row in enumerate(map(json.loads, f), 1):
                        original = target_of(row)
                        text = encode(json.loads(original), arm, order)
                        if compile_text(text, arm, order, strict=False) != original:
                            raise ValueError("Target changed")
                        (image,) = row["images"]
                        row["messages"] = prompt(image, text)
                        row["target_format"] = order + "_" + arm
                        dst.write(compact(row) + "\n")
                if i != study["sizes"][split]:
                    raise ValueError("Wrong arm size")
                result["artifacts"][str(path.relative_to(out))] = digest(path)
    record_json(out / "study.json", result)
    print("Bound four training arms", study["sizes"], study["training"])


def check(source, out):
    manifest = read(out / "study.json")
    if (
        manifest["script"] != digest(Path(__file__))
        or manifest["source"] != digest(source / "paired.json")
        or manifest["codec"] != digest(Path(__file__).with_name("edge_program.py"))
    ):
        raise ValueError("Study changed")
    recipes = []
    for order in ORDERS:
        for arm in ARMS:
            folder = out / order
            plan = config(source, folder, arm)
            if load_config(folder / f"{arm}.json") != plan:
                raise ValueError("Recipe changed")
            for name in (f"{arm}.json", f"{arm}.train.jsonl", f"{arm}.val.jsonl"):
                if digest(folder / name) != manifest["artifacts"][f"{order}/{name}"]:
                    raise ValueError("Altered target or configuration")
            for s in ("train", "val"):
                plan["data"].pop(s)
            plan["train"].pop("output_dir")
            recipes.append(plan)
    if any(x != recipes[0] for x in recipes):
        raise ValueError("Different optimization")
    return manifest


def train(source, out, order, arm):
    import torch

    study = check(source, out)
    folder = out / order
    run = folder / f"run_{arm}"
    if torch.cuda.device_count() != 1 or run.exists():
        raise ValueError("Require one assigned GPU and new run")
    torch.cuda.set_per_process_memory_fraction(0.70)
    result = main(folder / f"{arm}.json")
    if result["truncated_batches"]:
        raise ValueError("Truncated output")
    record_json(
        run / "complete.json",
        {
            "experiment": digest(out / "study.json"),
            "adapter": digest(run / "final/adapter_model.safetensors"),
            "steps_planned": study["training"]["steps"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("holdout", type=Path)
    b.add_argument("audit", type=Path)
    sub.add_parser("check")
    t = sub.add_parser("train")
    t.add_argument("order", choices=ORDERS)
    t.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    source, out = a.source.resolve(), a.out.resolve()
    if a.action == "build":
        build(source, a.holdout, a.audit, out)
    if a.action == "train":
        train(source, out, a.order, a.arm)
    if a.action != "train":
        print("Verified", check(source, out)["training"])
