"""Audit the model-visible image changes and execute both readings of a predicted ease interval."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from localize_sleeve_damage import digest
from semantic_sleeve_edit import emphasize
from test_natural_sleeve_photo_intervention import named
from test_selective_sleeve_edit import score_cut

from sewable.core.pattern import load_garmentcode
from sewable.gen.train import _load_images, load_config, load_processor, prompt_messages


def run(a):
    proto = read(a.pilot / "protocol.json")
    q = a.pilot / "queries.jsonl"
    if (
        digest(q) != proto["records"]
        or digest(a.drape / "protocol.json") != proto["source"]
    ):
        raise ValueError("Different image crossover")
    rows = [json.loads(s) for s in q.read_text().splitlines()]
    with (a.pilot / "scores.csv").open(newline="") as f:
        grades = {x["id"]: x for x in csv.DictReader(f)}
    pred = {
        x["id"]: x["text"]
        for x in map(json.loads, (a.pilot / "pred/raw.jsonl").read_text().splitlines())
    }
    if not (len(rows) == 4 and set(grades) == set(pred) == set(proto["cases"])):
        raise ValueError("Incomplete predictions")
    batch = read(a.pilot / "pred/batch_protocol.json")
    if digest(a.config) != batch["config_sha256"]:
        raise ValueError("Different frozen processor configuration")
    processor = load_processor(load_config(str(a.config)))
    results = []
    for i in (0, 2):
        left, right = rows[i : i + 2]
        text = [
            processor.apply_chat_template(
                prompt_messages(r), tokenize=False, add_generation_prompt=True
            )
            for r in (left, right)
        ]
        if text[0] != text[1]:
            raise ValueError("Prompt text differs at fixed receipt")
        inputs = processor(
            text=text,
            images=[im for r in (left, right) for im in _load_images(r)],
            return_tensors="pt",
            padding=True,
        )
        if not torch.equal(inputs["input_ids"][0], inputs["input_ids"][1]):
            raise ValueError("Model received different text")
        grids = inputs["image_grid_thw"]
        pix = inputs["pixel_values"]
        if (
            not torch.equal(grids[0], grids[1])
            or len(pix) != 2 * torch.prod(grids[0]).item()
        ):
            raise ValueError("Unexpected image preprocessing")
        x, y = pix.chunk(2)
        delta = (x - y).abs()
        patches = int((delta.max(dim=1).values > 0).sum().item())
        for r in (left, right):
            g = grades[r["id"]]
            h = g["history"]
            view = g["receipt"]
            cut = named(a.drape, view + "_source")
            orig = load_garmentcode(read(named(a.drape, h + "_source")))
            target = load_garmentcode(read(named(a.drape, h + "_target")))
            bits = width(arcs(load_garmentcode(read(cut))))
            if (
                g["front_op"] != g["back_op"]
                or g["front_op"] not in ("seam_equal", "ease")
                or not (float(g["q_min"]) == 1.0 and float(g["q_max"]) <= 1.002)
            ):
                raise ValueError(
                    "Expected the observed natural-sleeve operators and narrow interval"
                )
            for policy in ("ease_plain", "ease_gather", "ask_on_ease"):
                asks = int(g["front_op"] == "ease" and policy == "ask_on_ease")
                flag = g["front_op"] == "ease" and (
                    policy == "ease_gather" or (asks and h == "gather")
                )
                msg = format(int(flag), f"0{bits}b")
                with TemporaryDirectory(dir=a.pilot) as work:
                    first = Path(work) / "repair.json"
                    last = Path(work) / "edit.json"
                    repair(cut, msg, a.arm_mm, first, consistent=False)
                    emphasize(first, a.arm_mm, last, flag)
                    rp = score_cut(first, orig, False)[0]
                    ed = score_cut(last, target, False)[0]
                    keep = int(cut.read_bytes() == first.read_bytes())
                results.append(
                    {
                        "id": r["id"],
                        "receipt": view,
                        "history": h,
                        "policy": policy,
                        "asks": asks,
                        "selected": int(flag),
                        "correct": int(flag == (h == "gather")),
                        "repair": rp,
                        "edit": ed,
                        "joint": rp * ed,
                        "kept": keep,
                        "equal_complete_predictions": int(
                            pred[left["id"]] == pred[right["id"]]
                        ),
                        "patches_per_image": len(x),
                        "different_patches": patches,
                        "different_values": int((delta > 0).sum().item()),
                        "max_input_delta": float(delta.max().item()),
                    }
                )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pilot", "drape", "config", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--arm-mm", type=float, required=True)
    run(p.parse_args())
