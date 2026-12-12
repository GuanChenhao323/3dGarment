"""Map frozen quadrant descriptors to the existing generator width without adding parameters."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from extract_frozen_vision import DIM, verify
from mate_image_features import BLOCK, D, parts, protocol, validate
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SEED = 1213


def matrix(width, dim):
    rng = np.random.Generator(np.random.PCG64(SEED))
    return rng.standard_normal((width, dim), dtype=np.float32) / np.float32(
        np.sqrt(dim)
    )


def transform(x, mean, std, projection):
    if (
        x.ndim != 2
        or x.shape[1] != projection.shape[0]
        or mean.shape != std.shape
        or mean.shape != (x.shape[1],)
        or np.any(std < 0.01)
    ):
        raise ValueError("Incompatible features")
    y = ((x - mean) / std).clip(-5, 5) @ projection
    if not np.isfinite(y).all():
        raise ValueError("Invalid output")
    return y


def checksum(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def run(paired, original, tower, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    src = read(tower / "protocol.json")
    marker = tower / ("pilot.json" if pilot else "done.json")
    meta = read(marker)
    if (
        protocol(paired) != read(original / "protocol.json")
        or src["source"] != digest(original / "protocol.json")
        or src["code"] != digest(Path(__file__).with_name("extract_frozen_vision.py"))
        or src["helpers"] != signature(src["helpers"])
        or meta["source"] != digest(tower / "protocol.json")
    ):
        raise ValueError("Changed features")

    def block(path, n):
        if digest(path.with_suffix(".json")) != meta["files"][path.name]:
            raise ValueError("Different visual block")
        old = original / path.name
        validate(old, n)
        renders = read(old.with_suffix(".json"))["renders"]
        return verify(path, n, meta["source"], renders).reshape(n, -1), renders

    n, m = (128, 128) if pilot else (10000, 500)
    train = np.empty((n, 4 * DIM), np.float32)
    for start, path in parts(tower, "train", n):
        size = min(n - start, BLOCK)
        train[start : start + size] = block(path, size)[0]
    mean = train.mean(0, dtype=np.float64).astype(np.float32)
    std = train.std(0, ddof=1, dtype=np.float64).clip(0.01).astype(np.float32)
    proj = matrix(4 * DIM, D)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "paired": digest(paired / "paired.json"),
            "source": digest(marker),
            "code": digest(Path(__file__)),
            "helpers": signature(("extract_frozen_vision", "mate_image_features")),
            "seed": SEED,
            "pilot": pilot,
            "width": D,
            "block": BLOCK,
            "numpy": np.__version__,
            "projection": checksum(proj),
            "mean": checksum(mean),
            "std": checksum(std),
        },
    )
    proof = digest(out / "protocol.json")
    files = {}
    for split, total in (("train", n), ("val", m)):
        for start, path in parts(tower, split, total):
            size = min(total - start, BLOCK)
            if split == "train":
                x = train[start : start + size]
                renders = read((original / path.name).with_suffix(".json"))["renders"]
            else:
                x, renders = block(path, size)
            y = transform(x, mean, std, proj)
            dest = out / path.name
            if not dest.exists():
                with dest.open("xb") as f:
                    np.save(f, y, allow_pickle=False)
            record_json(
                dest.with_suffix(".json"),
                {
                    "stamp": proof,
                    "count": size,
                    "renders": renders,
                    "origin": meta["files"][path.name],
                    "features": digest(dest),
                },
            )
            if not np.array_equal(validate(dest, size), y):
                raise ValueError("Changed transformed descriptor")
            files[path.name] = digest(dest.with_suffix(".json"))
    record_json(out / "done.json", {"source": proof, "files": files})
    print("complete", n, m, D, len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "original", "tower", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
