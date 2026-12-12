"""Read only the paired train and validation renders. Store fixed pooled descriptors in home."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from predict_stitch_program import digest, read, record_json

BLOCK = 128
WIDTH = 12
D = WIDTH * WIDTH * 10


def describe(raw):
    """12x12 cells of darkness, local contrast and eight unsigned gradient bins."""
    with Image.open(io.BytesIO(raw)) as im:
        rgba = im.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba).convert(
            "RGB"
        )
        a = (
            1
            - np.asarray(
                rgb.convert("L").resize((192, 192), Image.Resampling.BOX),
                dtype=np.float32,
            )
            / 255
        )
    dy, dx = np.gradient(a)
    mag = np.hypot(dx, dy)
    theta = (np.arctan2(dy, dx) * 8 / np.pi) % 8
    idx = np.floor(theta).astype(np.int32)
    fract = theta - idx
    cells = (np.arange(192)[:, None] // 16 * WIDTH + np.arange(192)[None, :] // 16) * 8
    hist = sum(
        np.bincount(
            (cells + (idx + j) % 8).ravel(),
            weights=(mag * w).ravel(),
            minlength=WIDTH * WIDTH * 8,
        )
        for j, w in enumerate((1 - fract, fract))
    )
    hist = np.sqrt(hist.reshape(WIDTH, WIDTH, 8) / 256)
    tiles = a.reshape(WIDTH, 16, WIDTH, 16)
    parts = (tiles.mean((1, 3))[..., None], tiles.std((1, 3))[..., None], hist)
    return np.concatenate(parts, axis=2).reshape(D).astype(np.float32)


def protocol(paired):
    cfg = read(paired / "paired.json")
    if cfg["smoke"] or cfg["sizes"] != {"train": 10000, "val": 500}:
        raise ValueError("Requires the full paired development sets")
    for split in ("train", "val"):
        for arm in ("geometry", "program"):
            if cfg[split][arm]["sha256"] != digest(paired / f"{arm}.{split}.jsonl"):
                raise ValueError("Unfrozen source")
    return {
        "paired": digest(paired / "paired.json"),
        "code": digest(Path(__file__)),
        "width": D,
        "block": BLOCK,
    }


def roster(paired, split):
    if split not in ("train", "val"):
        raise ValueError("Development only")
    out = []
    with (
        (paired / f"geometry.{split}.jsonl").open() as f,
        (paired / f"program.{split}.jsonl").open() as g,
    ):
        for row, paired_row in zip(map(json.loads, f), map(json.loads, g), strict=True):
            if row["split"] != split or any(
                row[k] != paired_row[k]
                for k in ("split", "design_id", "garment_id", "images")
            ):
                raise ValueError("Mismatch between inputs")
            (image,) = row["images"]
            out.append((row["design_id"], image))
    return out


def parts(base, split, size):
    for start in range(0, size, BLOCK):
        yield start, base / f"{split}_{start:05d}.npy"


def validate(path, n):
    meta = read(path.with_suffix(".json"))
    if meta["features"] != digest(path) or meta["count"] != n:
        raise ValueError("Block changed or truncated")
    x = np.load(path, allow_pickle=False)
    if x.shape != (n, D) or not np.isfinite(x).all():
        raise ValueError("Corrupt features")
    return x


def load(base, split, pilot):
    size = {"train": 128 if pilot else 10000, "val": 128 if pilot else 500}[split]
    x = np.concatenate(
        [
            validate(path, min(BLOCK, size - start))
            for start, path in parts(base, split, size)
        ]
    )
    return x[:32] if split == "val" and pilot else x


def extract(paired, base, pilot):
    if not base.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Feature output must stay in the user's home")
    base.mkdir(parents=True, exist_ok=True)
    record_json(base / "protocol.json", protocol(paired))
    rows = {split: roster(paired, split) for split in ("train", "val")}
    if [len(v) for v in rows.values()] != [10000, 500] or len(
        {k for v in rows.values() for k, _ in v}
    ) != 10500:
        raise ValueError("Repeated or missing designs")
    for split, items in rows.items():
        n = BLOCK if pilot else len(items)
        for start, path in parts(base, split, n):
            group = items[start : start + BLOCK]
            if path.exists():
                validate(path, len(group))
                continue
            block = []
            sha = hashlib.sha256()
            for _, image in group:
                raw = Path(image).read_bytes()
                sha.update(hashlib.sha256(raw).digest())
                block.append(describe(raw))
            with path.open("xb") as f:
                np.save(f, np.stack(block), allow_pickle=False)
            record_json(
                path.with_suffix(".json"),
                {
                    "count": len(group),
                    "features": digest(path),
                    "renders": sha.hexdigest(),
                },
            )
            print(split, start + len(group), flush=True)
        print(split, load(base, split, pilot).shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--pilot", action="store_true")
    extract(**vars(p.parse_args()))
