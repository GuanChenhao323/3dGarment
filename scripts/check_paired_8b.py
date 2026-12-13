"""Preflight and record the original full development recipes, without test decoding."""

import argparse
import json
import shutil
from itertools import islice
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from prepare_stitch_8b import MODEL, RECIPE, recipe, verify
from train_stitch_program import audit

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import load_config, load_model, load_processor, make_collator


def summary(study):
    d = study / "paired"
    p = read(d / "paired.json")
    if (
        not study.resolve().is_relative_to(Path.home().resolve())
        or p["smoke"]
        or p["sizes"] != {"train": 10000, "val": 500}
    ):
        raise ValueError("Expected the full development recipe")
    if (
        read(study / "verified.json")
        != {
            "lock": digest(MODEL),
            **{k: digest(study / k / "paired.json") for k in ("paired", "smoke")},
        }
        or p["preparation"] != digest(Path(__file__).with_name("prepare_stitch_8b.py"))
        or p["base_config"] != digest(RECIPE)
        or p["model_lock"] != digest(MODEL)
    ):
        raise ValueError("Changed base preparation")
    cfg = {}
    for arm in ARMS:
        path = d / f"{arm}.json"
        obj = load_config(path)
        model = Path(obj["model"]["id"])
        if (
            obj != recipe(model, d, arm, False)
            or not (
                study / "smoke" / f"run_{arm}/final/adapter_model.safetensors"
            ).is_file()
        ):
            raise ValueError("Wrong recipe or incomplete pilot")
        smoke = json.loads(
            (study / f"smoke_{arm}.log").read_text().strip().splitlines()[-1]
        )
        if (smoke["n_train"], smoke["n_val"], smoke["truncated_batches"]) != (
            128,
            32,
            0,
        ):
            raise ValueError("Bad pilot")
        cfg[arm] = digest(path)
    verify(model, False)
    return {
        "configs": cfg,
        "inputs": digest(d / "paired.json"),
        "processor": digest(d / "processor_check.json"),
        "plan": p["training"],
        "tokens": {k: p["train"][k]["total"] for k in ARMS},
        "train_script": digest(Path(__file__).with_name("train_stitch_program.py")),
        "engine": digest(Path("sewable/gen/train.py")),
    }


def stress(study):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("One assigned GPU required")
    torch.cuda.set_per_process_memory_fraction(0.70)
    d = study / "paired"
    cfg = load_config(d / "program.json")
    mark = max(read(d / "processor_check.json"), key=lambda x: x["answer"])
    if (
        mark["arm"] != "program"
        or mark["answer"] != read(d / "paired.json")["train"]["program"]["max"] + 1
    ):
        raise ValueError("Expected longest program target")
    with (d / "program.train.jsonl").open() as f:
        sample = json.loads(next(islice(f, mark["rank"] - 1, None)))
    if sample["split"] != "train":
        raise ValueError("Training only")
    proc = load_processor(cfg)
    collate = make_collator(proc, cfg["data"]["max_length"])
    batch = collate([sample])
    if batch["input_ids"].shape[1] != mark["sequence"] or collate.stats["truncated"]:
        raise ValueError("Length mismatch")
    torch.manual_seed(cfg["train"]["seed"])
    model = load_model(cfg, for_training=True).to("cuda").train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**{k: v.to("cuda") for k, v in batch.items()}).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        [x for x in model.parameters() if x.requires_grad], 1.0, error_if_nonfinite=True
    )
    if grad.item() <= 0:
        raise ValueError("Missing gradient")
    return {
        "length": mark["sequence"],
        "loss": loss.item(),
        "grad_norm": grad.item(),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "optimizer_steps": 0,
    }


def run(study, out, mode):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    data = summary(study)
    d = study / "paired"
    if mode == "check":
        if any((d / f"run_{arm}").exists() for arm in ARMS):
            raise ValueError("Outputs already exist")
        audit(d, (study / "holdout").resolve())
        record_json(out / "preflight.json", data)
        print(
            data["plan"],
            data["tokens"],
            "free GiB",
            shutil.disk_usage(study).free // 2**30,
        )
        return
    if read(out / "preflight.json") != data:
        raise ValueError("Changed training inputs")
    if mode == "stress":
        result = stress(study)
    else:
        root = d / f"run_{mode}"
        result = json.loads((out / f"{mode}.log").read_text().strip().splitlines()[-1])
        if result != {
            "output_dir": str(root),
            "n_train": 10000,
            "n_val": 500,
            "truncated_batches": 0,
        } or read(root / "train_config.json") != load_config(d / f"{mode}.json"):
            raise ValueError("Inconsistent trained arm")
        result.update(
            weights=digest(root / "final/adapter_model.safetensors"),
            adapter=digest(root / "final/adapter_config.json"),
        )
    record_json(out / (mode + ".json"), result)
    print(mode, "complete", result.get("peak_mib", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("mode", choices=("check", "stress", *ARMS))
    run(**vars(ap.parse_args()))
