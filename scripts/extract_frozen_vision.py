"""Frozen quadrant-pooled vision features from exactly the paired development renders."""

import argparse
import hashlib
import io
import time
from pathlib import Path

import numpy as np
from mate_image_features import BLOCK, parts, protocol, roster, validate
from PIL import Image
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SIDE = 256
DIM = 2560


def pool(x):
    if x.shape != (64, DIM) or not np.isfinite(x).all():
        raise ValueError("Bad patch count")
    return x.reshape(2, 4, 2, 4, DIM).mean((1, 3)).reshape(4, DIM)


def encode(raw, model, processor):
    import torch

    with Image.open(io.BytesIO(raw)) as im:
        if im.width != im.height:
            raise ValueError("Expected square image")
        rgba = im.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba).convert(
            "RGB"
        )
        inputs = processor(
            images=rgb.resize((SIDE, SIDE), Image.Resampling.LANCZOS),
            do_resize=False,
            return_tensors="pt",
        )
    grid = inputs["image_grid_thw"]
    if grid.tolist() != [[1, 16, 16]]:
        raise ValueError("Unexpected grid")
    with torch.inference_mode():
        tokens, _ = model(inputs["pixel_values"].float(), grid_thw=grid)
    return pool(tokens.float().numpy())


def verify(path, n, stamp, source):
    meta = read(path.with_suffix(".json"))
    if (
        meta["stamp"] != stamp
        or meta["count"] != n
        or meta["renders"] != source
        or meta["features"] != digest(path)
    ):
        raise ValueError("Changed features")
    x = np.load(path, allow_pickle=False)
    if x.shape != (n, 4, DIM) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Corrupted block")
    return x


def block(rows, path, stamp, model, processor, source):
    if path.exists():
        verify(path, len(rows), stamp, source)
        return
    sha = hashlib.sha256()
    features = []
    start = time.monotonic()
    for i, (_, name) in enumerate(rows):
        raw = Path(name).read_bytes()
        sha.update(hashlib.sha256(raw).digest())
        features.append(encode(raw, model, processor))
        if i + 1 in (8, 64):
            print(path.stem, i + 1, round(time.monotonic() - start, 2), flush=True)
    if sha.hexdigest() != source:
        raise ValueError("Image bytes or order changed")
    with path.open("xb") as f:
        np.save(f, np.stack(features), allow_pickle=False)
    record_json(
        path.with_suffix(".json"),
        {
            "stamp": stamp,
            "count": len(rows),
            "renders": source,
            "features": digest(path),
        },
    )
    verify(path, len(rows), stamp, source)


def run(paired, original, model_root, out, pilot):
    import torch
    import transformers
    from learn_paired_sleeve_image_direction import load_vision

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    if protocol(paired) != read(original / "protocol.json"):
        raise ValueError("Changed paired cohort")
    if model_root.name != "Qwen3-VL-4B-Instruct":
        raise ValueError("Wrong tower")
    model, processor, weights = load_vision(model_root)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("mate_image_features", "learn_paired_sleeve_image_direction")
            ),
            "source": digest(original / "protocol.json"),
            "weights": weights,
            "side": SIDE,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "processor": digest(model_root / "preprocessor_config.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for split, size in (("train", 10000), ("val", 500)):
        rows = roster(paired, split)
        if len(rows) != size:
            raise ValueError("Missing images")
        for start, path in parts(out, split, BLOCK if pilot else size):
            old = original / path.name
            group = rows[start : start + BLOCK]
            validate(old, len(group))
            source = read(old.with_suffix(".json"))["renders"]
            block(group, path, stamp, model, processor, source)
            files[path.name] = digest(path.with_suffix(".json"))
            print("block", split, start + len(group), flush=True)
    record_json(
        out / ("pilot.json" if pilot else "done.json"),
        {"source": stamp, "files": files},
    )
    print("complete", len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "original", "model_root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
