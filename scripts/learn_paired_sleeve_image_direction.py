"""Fit a signed photographic change from four paired garments, test on eight disjoint designs."""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from PIL import Image
from prepare_recovered_drapes import record_json


def unit(x):
    length = np.linalg.norm(x)
    if length < 1e-12:
        raise ValueError("Degenerate photograph representation")
    return x / length


def load_vision(root):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoImageProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    torch.set_num_threads(1)
    config = AutoConfig.from_pretrained(root, local_files_only=True).vision_config
    config._attn_implementation = "sdpa"
    model = Qwen3VLVisionModel(config).eval()
    index = read(root / "model.safetensors.index.json")["weight_map"]
    prefix = "model.visual."
    keys = {k[len(prefix) :]: v for k, v in index.items() if k.startswith(prefix)}
    weights = model.state_dict()
    if set(keys) != set(weights):
        raise ValueError("Incomplete vision tower")
    checksum = hashlib.sha256()
    with torch.no_grad():
        for shard in sorted(set(keys.values())):
            with safe_open(root / shard, framework="pt", device="cpu") as f:
                for name in sorted(n for n, v in keys.items() if v == shard):
                    t = f.get_tensor(prefix + name)
                    if t.shape != weights[name].shape:
                        raise ValueError("Vision tensor shape changed")
                    checksum.update(name.encode())
                    checksum.update(t.view(torch.uint8).numpy())
                    weights[name].copy_(t)
    processor = AutoImageProcessor.from_pretrained(
        root, local_files_only=True, use_fast=True
    )
    return model, processor, checksum.hexdigest()


def features(path, model, processor):
    import torch

    with Image.open(path) as im:
        if im.width != im.height:
            raise ValueError("Different registered camera aspect")
        rgb = im.convert("RGB").resize((448, 448), Image.Resampling.LANCZOS)
        grey = (
            1.0
            - np.asarray(
                rgb.convert("L").resize((32, 32), Image.Resampling.BOX), dtype=float
            )
            / 255
        )
        inputs = processor(images=rgb, do_resize=False, return_tensors="pt")
        grid = inputs["image_grid_thw"]
        if grid.tolist() != [[1, 28, 28]]:
            raise ValueError("Unexpected vision patch layout")
        with torch.inference_mode():
            merged, _ = model(inputs["pixel_values"].float(), grid_thw=grid)
        patches = merged.float().numpy().reshape(14, 14, -1)
        quadrants = [
            unit(patches[i : i + 7, j : j + 7].mean(axis=(0, 1)))
            for i in (0, 7)
            for j in (0, 7)
        ]
    return {
        "pixels": unit(grey.ravel()),
        "vision_global": unit(patches.mean(axis=(0, 1))),
        "vision_spatial": unit(np.concatenate(quadrants)),
    }


def readout(examples):
    plain, gather = (np.stack(x) for x in zip(*examples, strict=True))
    return unit((gather - plain).mean(axis=0)), (
        gather.mean(axis=0) + plain.mean(axis=0)
    ) / 2


def run(a):
    images = a.root / "images"
    reg = read(a.study / "protocol.json")
    allcases = read(images / "summary.json")
    tests = {v["gid"]: v for v in reg["cases"].values()}
    donors = sorted(set(allcases) - set(tests))
    if len(tests) != 8 or len(donors) != 4 or set(tests) - set(allcases):
        raise ValueError(
            "Expected four disjoint donor designs and eight registered tests"
        )
    controls = {}
    with a.controls.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("repair", "keep"):
                controls[r["block"], int(r["rank"]), r["history"], r["method"]] = r
    if len(controls) != 32:
        raise ValueError("Incomplete connected CAD controls")
    a.out.mkdir(parents=True, exist_ok=True)
    model, processor, weights = load_vision(a.model)
    stamp = {
        "code": digest(Path(__file__)),
        "image_protocol": digest(images / "protocol.json"),
        "image_summary": digest(images / "summary.json"),
        "study": digest(a.study / "protocol.json"),
        "controls": digest(a.controls),
        "vision_SHA256": weights,
        "model_config": digest(a.model / "config.json"),
        "processor_config": digest(a.model / "preprocessor_config.json"),
        "donors": donors,
    }
    record_json(a.out / "protocol.json", stamp)
    bank = {}
    for idx, gid in enumerate(donors + list(tests)):
        sid = gid.split("__")[-1]
        for tag in ("plain0", "gather0", "keep1", "repair1"):
            path = images / sid / (tag + ".png")
            if digest(path) != allcases[gid]["renders"][tag]["image"]:
                raise ValueError("Different registered photo")
            out = a.out / f"feature_{idx}_{tag}.npz"
            if not out.exists():
                values = features(path, model, processor)
                with TemporaryDirectory(dir=a.out) as tmp:
                    temp_path = Path(tmp) / "feature.npz"
                    np.savez_compressed(temp_path, **values)
                    temp_path.replace(out)
            with np.load(out) as d:
                bank[gid, tag] = {k: d[k] for k in d.files}
    rows = score_bank(bank, donors, tests, controls)
    save_scores(a.out / "scores.csv", rows)


def score_bank(bank, donors, tests, controls):
    rows = []
    for feature in ("pixels", "vision_global", "vision_spatial"):

        def pair(gid, relative, swapped=False, feature=feature):
            x = [bank[gid, tag][feature] for tag in ("plain0", "gather0")]
            if relative:
                x = [v - bank[gid, "keep1"][feature] for v in x]
            return x[::-1] if swapped else x

        for mode in ("single", "one_reference", "swapped", "two_references"):
            relative = mode == "one_reference"
            examples = [
                pair(g, relative, mode == "swapped" and i % 2 == 1)
                for i, g in enumerate(donors)
            ]
            direction, center = readout(examples)
            for gid, c in tests.items():
                for history, vec in zip(
                    ("plain", "gather"), pair(gid, relative), strict=True
                ):
                    if mode == "two_references":
                        score = np.linalg.norm(
                            vec - bank[gid, "repair1"][feature]
                        ) - np.linalg.norm(vec - bank[gid, "keep1"][feature])
                    else:
                        score = (vec - center) @ direction
                    action = "keep" if score >= 0 else "repair"
                    result = controls[c["block"], c["rank"], history, action]
                    rows.append(
                        {
                            "block": c["block"],
                            "rank": c["rank"],
                            "history": history,
                            "feature": feature,
                            "method": mode,
                            "score": float(score),
                            "action": action,
                            "correct": int((history == "gather") == (action == "keep")),
                            "repair": result["repair"],
                            "edit": result["edit"],
                            "joint": result["joint"],
                        }
                    )
    return rows


def save_scores(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "controls", "model", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
