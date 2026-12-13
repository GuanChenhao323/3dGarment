"""Two-stage validation with the full 8B adapters. The model sees only an image prompt."""

import argparse
import hashlib
import time
from pathlib import Path

from check_paired_8b import summary
from predict_stitch_program import (
    batches,
    collect,
    digest,
    identity,
    model_input,
    prepare,
    read,
    record_json,
)
from seam_fragments import signature
from stitch_greedy import Greedy
from stitch_prefix import Prefix

from sewable.gen.stitch_program import ARMS, compact
from sewable.gen.train import generate_texts, load_config, load_model, load_processor

BATCH = 8
CAP = 8192
SIZE = 500


def plan(study, fits, pilot, out):
    """Bind to the training preflight and grammar before opening either adapter."""
    d = study / "paired"
    saved = summary(study)
    if read(fits / "preflight.json") != saved:
        raise ValueError("Changed fit")
    p = read(pilot / "grade/protocol.json")
    helpers = signature(("stitch_greedy", "stitch_prefix"))
    code = signature(
        ("predict_stitch_program", "score_stitch_program", "solve_local_seam_graph")
    )
    for arm in ARMS:
        old = p[arm]
        if (
            old["helpers"] != helpers
            or old["model"] != load_config(d / f"{arm}.json")["model"]
            or old["base_script"] != code["predict_stitch_program"]
            or old["max_new_tokens"] != CAP
            or old["generator"] != saved["engine"]
            or old["codec"] != digest(Path("sewable/gen/stitch_program.py"))
            or p["score"] != code["score_stitch_program"]
            or p["solver"] != code["solve_local_seam_graph"]
            or p["transfer"] != digest(Path("sewable/eval/sewability.py"))
        ):
            raise ValueError("Changed decoder or evaluator")
    prepare(d, None, out, "val", SIZE)
    inputs = read(out / "inputs.json")
    if inputs["max_new_tokens"] != CAP or any(
        not Path(model_input(x)["images"][0]).is_file() for x in inputs["cases"]
    ):
        raise ValueError("Invalid development inputs")
    spec = {
        "inputs": digest(out / "inputs.json"),
        "script": digest(Path(__file__)),
        "fit": digest(fits / "preflight.json"),
        "helpers": helpers,
        "code": code,
        "pilot": digest(pilot / "grade/protocol.json"),
        "batch": BATCH,
        "max_new_tokens": CAP,
        "first": BATCH,
        "n": SIZE,
    }
    record_json(out / "plan.json", spec)
    return inputs


def trained(study, fits, arm):
    d = study / "paired"
    root = d / f"run_{arm}"
    cfg = load_config(d / f"{arm}.json")
    record = read(fits / f"{arm}.json")
    adapter = root / "final"
    proof = {
        "weights": digest(adapter / "adapter_model.safetensors"),
        "adapter": digest(adapter / "adapter_config.json"),
    }
    if (
        record
        != {
            "output_dir": str(root),
            "n_train": 10000,
            "n_val": SIZE,
            "truncated_batches": 0,
            **proof,
        }
        or read(root / "train_config.json") != cfg
    ):
        raise ValueError("Unverified adapter")
    return cfg, adapter, {**proof, "config": digest(root / "train_config.json")}


def checked_batch(group, arm, rec):
    if (
        rec["ranks"] != [x["rank"] for x in group]
        or rec["prompts"] != identity(group)
        or not all(len(rec[k]) == len(group) for k in ("raw", "texts", "diagnostics"))
    ):
        raise ValueError("Incomplete or reordered batch")
    for text, raw, stat in zip(
        rec["texts"], rec["raw"], rec["diagnostics"], strict=True
    ):
        node = Prefix(arm)
        if (
            not node.feed(raw)
            or node.done != stat["complete"]
            or node.phase != stat["phase"]
            or text != (raw if node.done else "")
            or not 0 <= stat["tokens"] <= CAP
            or (node.done and stat["dead_end"])
            or (not node.done and not stat["dead_end"] and stat["tokens"] != CAP)
        ):
            raise ValueError("Different grammar, termination or failure policy")


def decode_group(model, processor, group, arm):
    from transformers import LogitsProcessorList

    guard = Greedy(processor.tokenizer, arm, len(group))
    start = time.monotonic()
    raw = generate_texts(
        model,
        processor,
        [model_input(x) for x in group],
        CAP,
        logits_processor=LogitsProcessorList([guard]),
        batch_size=len(group),
    )
    stats = guard.diagnostics(raw)
    return {
        "prompts": identity(group),
        "ranks": [x["rank"] for x in group],
        "texts": [t if z["complete"] else "" for t, z in zip(raw, stats, strict=True)],
        "raw": raw,
        "diagnostics": stats,
        "seconds": time.monotonic() - start,
    }


def predict(study, fits, out, arm, inputs, n):
    import torch
    from peft import PeftModel

    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one assigned device")
    cfg, adapter, proof = trained(study, fits, arm)
    folder = out / arm
    folder.mkdir(exist_ok=True)
    spec = read(out / "plan.json")
    record_json(
        folder / "protocol.json", {**spec, "arm": arm, "model": cfg["model"], **proof}
    )
    model = None
    for group in batches(inputs["cases"][:n], BATCH):
        rank = group[0]["rank"]
        path = folder / f"batch_{rank:04d}.json"
        if path.exists():
            checked_batch(group, arm, read(path))
            continue
        if n == SIZE and rank == 1:
            raise ValueError("Missing first batch")
        if model is None:
            torch.cuda.set_per_process_memory_fraction(0.65)
            processor = load_processor(cfg)
            model = PeftModel.from_pretrained(
                load_model(cfg, for_training=False), str(adapter)
            ).to("cuda")
        rec = decode_group(model, processor, group, arm)
        checked_batch(group, arm, rec)
        record_json(path, rec)
        print(
            arm,
            rank,
            len(group),
            sum(s["complete"] for s in rec["diagnostics"]),
            round(rec["seconds"], 2),
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )


def subset(out, inputs):
    """Expose an eight-row view without running the generator again."""
    first = out / "first"
    first.mkdir(exist_ok=True)
    record_json(first / "inputs.json", {**inputs, "cases": inputs["cases"][:BATCH]})
    for arm in ARMS:
        dest = first / arm
        dest.mkdir(exist_ok=True)
        src = out / arm
        base = read(src / "protocol.json")
        if base["inputs"] != digest(out / "inputs.json"):
            raise ValueError("Unmatched parent")
        record_json(
            dest / "protocol.json",
            {
                **base,
                "inputs": digest(first / "inputs.json"),
                "n": BATCH,
                "parent": base["inputs"],
            },
        )
        path = src / "batch_0001.json"
        checked_batch(inputs["cases"][:BATCH], arm, read(path))
        record_json(dest / path.name, read(path))
        if digest(dest / path.name) != digest(path):
            raise ValueError("Changed first outputs")
    return first


def score(out, inputs, pilot, refs, n):
    import csv

    from score_stitch_program import run, summarize

    frozen = read(pilot / "grade/protocol.json")
    if digest(refs) != frozen["reference"]:
        raise ValueError("Different references")
    first = subset(out, inputs)
    pred = first if n == BATCH else out
    grade = pred / "grade"
    group = read(pred / "inputs.json")
    arms = {}
    texts = []
    for arm in ARMS:
        arms[arm], answers = collect(pred, arm, group)
        texts.append(hashlib.sha256(compact(answers).encode()).hexdigest())
        for g in batches(group["cases"], BATCH):
            checked_batch(g, arm, read(pred / arm / f"batch_{g[0]['rank']:04d}.json"))
    if not (grade / "summary.json").exists():
        run(pred, refs, grade)
    proof = read(grade / "protocol.json")
    if proof != {**frozen, **arms, "texts": texts}:
        raise ValueError("Wrong paired protocol")
    with (grade / "scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if n == SIZE:
        with (first / "grade/scores.csv").open(newline="") as f:
            if list(csv.DictReader(f)) != [r for r in rows if int(r["rank"]) <= BATCH]:
                raise ValueError("First scores changed")
    for r in rows:
        for k, v in r.items():
            if k in ("arm", "status", "method"):
                continue
            r[k] = (
                None
                if not v
                else (float(v) if k in ("iou", "cd_mm", "f1", "max_l1_mm") else int(v))
            )
        if (r["max_l1_mm"] or 0) > 10.00001:
            raise ValueError("Movement limit exceeded")
    if summarize(rows, n) != read(grade / "summary.json"):
        raise ValueError("Score totals changed")
    record_json(
        pred / "graded.json",
        {
            "n": n,
            "scores": digest(grade / "scores.csv"),
            "protocol": digest(grade / "protocol.json"),
            "batches": {
                arm: [
                    digest(pred / arm / f"batch_{g[0]['rank']:04d}.json")
                    for g in batches(group["cases"], BATCH)
                ]
                for arm in ARMS
            },
        },
    )
    print("verified paired scores", n, len(rows))


def require_first(out):
    first = out / "first"
    stamp = read(first / "graded.json")
    if (
        stamp["n"] != BATCH
        or stamp["scores"] != digest(first / "grade/scores.csv")
        or stamp["protocol"] != digest(first / "grade/protocol.json")
        or any(
            stamp["batches"][arm] != [digest(out / arm / "batch_0001.json")]
            for arm in ARMS
        )
    ):
        raise ValueError("First grade changed")


def main(study, fits, pilot, out, mode, n, refs):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output required")
    inputs = plan(study, fits, pilot, out)
    if mode == "prepare":
        print(
            "prepared", len(inputs["cases"]), len(list(batches(inputs["cases"], BATCH)))
        )
        return
    if n == SIZE:
        require_first(out)
    if mode == "score":
        for arm in ARMS:
            cfg, _, proof = trained(study, fits, arm)
            if read(out / arm / "protocol.json") != {
                **read(out / "plan.json"),
                "arm": arm,
                "model": cfg["model"],
                **proof,
            }:
                raise ValueError("Changed adapter record")
        score(out, inputs, pilot, refs, n)
    else:
        if refs is not None:
            raise ValueError("No reference path for prediction")
        predict(study, fits, out, mode, inputs, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "fits", "pilot", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("mode", choices=["prepare", "score", *ARMS])
    ap.add_argument("--n", type=int, choices=(BATCH, SIZE), default=BATCH)
    ap.add_argument("--refs", type=Path)
    main(**vars(ap.parse_args()))
