"""Decode four edge-program adapters on the same validation images. Score in a separate step."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import edge_reach
from edge_program import ARMS, ORDERS, compile_text, prompt
from fit_edge_ablation import check
from predict_stitch_program import batches, digest, read, record_json
from score_stitch_program import ERRORS, assess, reference, summarize

from sewable.gen.stitch_program import compact
from sewable.gen.train import generate_texts, load_config, load_model, load_processor


def visible(case):
    if set(case) != {"rank", "design_id", "garment_id", "images"}:
        raise ValueError("Unexpected model input")
    (image,) = case["images"]
    return {"images": [image], "messages": prompt(image)}


def identity(group):
    return hashlib.sha256(compact([visible(c) for c in group]).encode()).hexdigest()


def protocol(study, inputs, order, arm):
    folder = study / order
    run = folder / f"run_{arm}"
    saved = read(run / "complete.json")
    manifest = read(inputs)
    info = read(study / "study.json")
    if (
        manifest["paired"] != info["source"]
        or manifest["split"] != "val"
        or not manifest["cases"]
        or len(manifest["cases"]) > info["sizes"]["val"]
        or saved["experiment"] != digest(study / "study.json")
        or saved["adapter"] != digest(run / "final/adapter_model.safetensors")
        or read(run / "train_config.json") != load_config(folder / f"{arm}.json")
    ):
        raise ValueError("Inconsistent training or input manifest")
    if manifest["max_new_tokens"] != 8192 or any(
        x["rank"] != i for i, x in enumerate(manifest["cases"], 1)
    ):
        raise ValueError("Invalid validation rank or budget")
    return {
        "study": saved["experiment"],
        "inputs": digest(inputs),
        "code": digest(Path(__file__)),
        "adapter": saved["adapter"],
        "adapter_config": digest(run / "final/adapter_config.json"),
        "train": digest(run / "train_config.json"),
        "arm": arm,
        "order": order,
        "batch": 2,
    }


def predict(study, inputs, out, order, arm):
    import torch
    from peft import PeftModel

    job = protocol(study, inputs, order, arm)
    dest = out / order / arm
    dest.mkdir(exist_ok=True, parents=True)
    record_json(dest / "protocol.json", job)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one GPU")
    torch.cuda.set_per_process_memory_fraction(0.4)
    cfg = load_config(study / order / f"{arm}.json")
    processor = load_processor(cfg)
    model = PeftModel.from_pretrained(
        load_model(cfg, for_training=False), str(study / order / f"run_{arm}/final")
    )
    model.to("cuda")
    data = read(inputs)
    for group in batches(data["cases"], job["batch"]):
        path = dest / f"batch_{group[0]['rank']:04d}.json"
        if path.exists():
            verify_batch(group, read(path))
            continue
        texts = generate_texts(
            model,
            processor,
            [visible(c) for c in group],
            data["max_new_tokens"],
            batch_size=job["batch"],
        )
        result = {
            "prefix": identity(group),
            "ranks": [c["rank"] for c in group],
            "texts": texts,
        }
        verify_batch(group, result)
        record_json(path, result)
        print(order, arm, result["ranks"], flush=True)


def verify_batch(group, b):
    if (
        b["prefix"] != identity(group)
        or b["ranks"] != [c["rank"] for c in group]
        or len(group) != len(b["texts"])
        or not all(isinstance(t, str) for t in b["texts"])
    ):
        raise ValueError("Mismatched predictions")


def evaluate(rank, order, arm, text, gt):
    error = None
    try:
        translated = compile_text(text, arm, order)
    except ERRORS as exc:
        translated = ""
        error = str(exc)
    rows, trace = assess(rank, arm, translated, *gt)
    trace.update(compile_error=error, compiled=translated)
    return rows, trace


def score(study, inputs, out, refs):
    cases = read(inputs)["cases"]
    outputs = {}
    adapters = set()
    for order in ORDERS:
        for arm in ARMS:
            folder = out / order / arm
            job = protocol(study, inputs, order, arm)
            if read(folder / "protocol.json") != job or job["adapter"] in adapters:
                raise ValueError("Stale or duplicated model")
            adapters.add(job["adapter"])
            outputs[order, arm] = []
            for group in batches(cases, job["batch"]):
                saved = read(folder / f"batch_{group[0]['rank']:04d}.json")
                verify_batch(group, saved)
                outputs[order, arm].extend(saved["texts"])
    wanted = {x["garment_id"] for x in cases}
    with refs.open() as f:
        answers = [x for x in map(json.loads, f) if x["garment_id"] in wanted]
    truth = {x["garment_id"]: x for x in answers}
    if len(answers) != len(cases) or len(wanted) != len(cases) or set(truth) != wanted:
        raise ValueError("Reference mismatch")
    dest = out / "scores"
    dest.mkdir(exist_ok=False)
    record_json(
        dest / "protocol.json",
        {
            "inputs": digest(inputs),
            "reference": digest(refs),
            "study": digest(study / "study.json"),
            "score": digest(Path(__file__).with_name("score_stitch_program.py")),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "adapters": sorted(adapters),
            "secondary": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "edge_reach",
                    "seam_reach",
                    "stitch_topology",
                    "evaluate_edge_ablation",
                )
            },
            "generations": {
                o + "_" + a: hashlib.sha256(compact(v).encode()).hexdigest()
                for (o, a), v in outputs.items()
            },
        },
    )
    rows = {k: [] for k in ORDERS}
    diagnostics = []
    for i, x in enumerate(cases):
        r = truth[x["garment_id"]]
        if (
            r["split"] != "val"
            or r["images"] != x["images"]
            or r["design_id"] != x["design_id"]
        ):
            raise ValueError("Wrong validation design")
        gt = reference(r)
        for (order, arm), texts in outputs.items():
            data, trace = evaluate(i + 1, order, arm, texts[i], gt)
            rows[order].extend(data)
            diagnostics.append(edge_reach.measure(order, arm, data, trace, gt[0]))
            record_json(
                dest / f"{order}_{arm}_{i+1:04d}.json", json.loads(compact(trace))
            )
    record_json(dest / "reach.json", edge_reach.summarize(diagnostics, len(cases)))
    with (dest / "reach.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostics[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(diagnostics)
    for k, v in rows.items():
        record_json(dest / f"{k}.json", summarize(v, len(cases)))
        with (dest / f"{k}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(v[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "study", "inputs", "out"):
        p.add_argument(key, type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    pred = sub.add_parser("predict")
    pred.add_argument("order", choices=ORDERS)
    pred.add_argument("arm", choices=ARMS)
    sub.add_parser("score").add_argument("refs", type=Path)
    a = p.parse_args()
    source, study = a.source.resolve(), a.study.resolve()
    check(source, study)
    cohort = read(a.inputs)
    if (
        cohort["source"] != digest(source / "geometry.val.jsonl")
        or cohort["split"] != "val"
    ):
        raise ValueError("Validation only")
    with (source / "geometry.val.jsonl").open() as f:
        for x in cohort["cases"]:
            r = json.loads(next(f))
            if any(x[k] != r[k] for k in ("images", "garment_id", "design_id")):
                raise ValueError("Wrong evaluation order")
    if a.action == "predict":
        predict(study, a.inputs, a.out, a.order, a.arm)
    else:
        score(study, a.inputs, a.out, a.refs)
