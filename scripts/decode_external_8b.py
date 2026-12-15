"""Replay both frozen development adapters on previously selected external front views."""

import argparse
import hashlib
from pathlib import Path

import decode_paired_development as dev
import paired_controls as controls
from draw_external_fronts import SAMPLE, N, folder
from draw_port_stream import checked
from external_8b_capacity import PREVIOUS, population
from paired_endpoint import DEVELOPMENT, cohort, predictions, preflight
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import _load_images, load_config, load_processor, prompt_messages

SIZE = N * SAMPLE


def render(processor, case):
    return processor.apply_chat_template(
        prompt_messages(dev.model_input(case)),
        tokenize=False,
        add_generation_prompt=True,
    )


def audit_prompt(processor, cases):
    neutral = render(processor, {**cases[0], "images": ["neutral.png"]})
    if not neutral or any(render(processor, c) != neutral for c in cases):
        raise ValueError("Image path in language prompt")
    records = [dev.model_input(c) for c in cases[: dev.BATCH]]
    images = [x for r in records for x in _load_images(r)]
    processor.tokenizer.padding_side = "left"
    batch = processor(
        text=[neutral] * len(records), images=images, padding=True, return_tensors="pt"
    )
    shape = list(batch["input_ids"].shape)
    if (
        shape[0] != dev.BATCH
        or len(images) != dev.BATCH
        or not batch["pixel_values"].numel()
    ):
        raise ValueError("Incomplete image batch")
    return {
        "prompt": hashlib.sha256(neutral.encode()).hexdigest(),
        "first_shape": shape,
    }


def manifest(pred):
    cases, files = population(pred)
    rows = []
    for i, c in enumerate(cases, 1):
        path = folder(c) / (c["name"] + "_camera_front.png")
        if digest(path) != checked(pred, files, i)["image"]:
            raise ValueError("External image changed")
        rows.append({"rank": i, "design_id": i, "garment_id": i, "images": [str(path)]})
    inputs = {
        "cases": rows,
        "source": PREVIOUS,
        "split": "external",
        "max_new_tokens": dev.CAP,
    }
    cohort(inputs, "external", SIZE)
    return inputs


def main(study, fits, validation, pred, out, mode):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, base, frozen = preflight(study, fits, validation)
    inputs = manifest(pred)
    config, lookup = controls.freeze(study)
    processor = load_processor(load_config(study / "paired/geometry.json"))
    audit = audit_prompt(processor, inputs["cases"])
    del processor
    out.mkdir(exist_ok=True, parents=True)
    record_json(out / "inputs.json", inputs)
    plan = {
        **base,
        "inputs": digest(out / "inputs.json"),
        "n": SIZE,
        "first": dev.BATCH,
        "development": DEVELOPMENT,
        "external": PREVIOUS,
        "audit": audit,
        "controls": config,
        "driver": digest(Path(__file__)),
        "external_helpers": signature(
            (
                "paired_endpoint",
                "draw_external_fronts",
                "draw_port_stream",
                "external_8b_capacity",
            )
        ),
    }
    record_json(out / "plan.json", plan)
    if mode == "audit":
        print("Verified front images", SIZE, audit)
        return
    if mode in ARMS:
        dev.predict(study, fits, out, mode, inputs, SIZE)
        return
    if mode != "project":
        raise ValueError("Unknown action")
    proof, seals = predictions(out, inputs, plan, frozen)
    # preflight supplies a development reference digest. There is no external declaration file.
    proof["reference"] = None
    record_json(out / "decoded.json", {"batches": seals, "protocol": proof})
    _, stamp = controls.project(out, inputs, proof, config, lookup, out / "blind")
    record_json(
        out / "projected.json",
        {
            "blind": stamp,
            "decoded": digest(out / "decoded.json"),
            "plan": digest(out / "plan.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "fits", "validation", "pred", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("mode", choices=["audit", *ARMS, "project"])
    main(**vars(parser.parse_args()))
