"""Pool multiscale image derivatives from one ordered pass over frozen development renders."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
from mate_image_features import BLOCK, parts, protocol, roster, validate
from PIL import Image
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SIZE = 32


def bands(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.size != (800, 800):
            raise ValueError("Different image size")
        rgba = im.convert("RGBA")
        grey = Image.alpha_composite(Image.new("RGBA", im.size, "white"), rgba).convert(
            "L"
        )
        base = np.asarray(
            grey.resize((256, 256), Image.Resampling.BOX), dtype=np.float32
        )

    def pool(x):
        n = x.shape[0] // SIZE
        return x.reshape(SIZE, n, SIZE, n).mean((1, 3))

    z = (255 - base) / 255
    values = [pool(z)]
    for k in (8, 4, 2, 1):
        n = len(z) // k
        x = z.reshape(n, k, n, k).mean((1, 3))
        y = np.pad(x, 1, mode="edge")
        for view in (y, y.T):
            d = np.abs(view[1:-1, 2:] + view[1:-1, :-2] - 2 * view[1:-1, 1:-1])
            values.append(pool(d if view is y else d.T))
    return np.sqrt(np.stack(values)).astype(np.float16)


def verify(f, n, source, stamp):
    meta = read(f.with_suffix(".json"))
    if meta != {"count": n, "renders": source, "stamp": stamp, "features": digest(f)}:
        raise ValueError("Changed image block")
    a = np.load(f, allow_pickle=False)
    if (
        a.shape != (n, 9, SIZE, SIZE)
        or a.dtype != np.float16
        or not np.isfinite(a).all()
    ):
        raise ValueError("Corrupt descriptors")
    return a


def load(folder, split, small, paired):
    n = {"train": 128 if small else 10000, "val": 128 if small else 500}[split]
    meta = read(folder / "protocol.json")
    stamp = digest(folder / "protocol.json")
    complete = read(folder / ("pilot.json" if small else "done.json"))
    if (
        meta["paired"] != paired
        or meta["code"] != digest(Path(__file__))
        or stamp != complete["source"]
    ):
        raise ValueError("Different descriptor source")
    result = []
    for i, f in parts(folder, split, n):
        if digest(f.with_suffix(".json")) != complete["files"][f.name]:
            raise ValueError("Different block")
        result.append(verify(f, min(BLOCK, n - i), meta["renders"][f.name], stamp))
    return np.concatenate(result).astype(np.float32)


def run(paired, original, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()) or read(
        original / "protocol.json"
    ) != protocol(paired):
        raise ValueError("Wrong dataset")
    out.mkdir(parents=True, exist_ok=True)
    renders = {}
    sizes = {"train": 10000, "val": 500}
    for split, size in sizes.items():
        for i, f in parts(original, split, size):
            validate(f, min(BLOCK, size - i))
            renders[f.name] = read(f.with_suffix(".json"))["renders"]
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": digest(paired / "paired.json"),
            "helpers": signature(("mate_image_features",)),
            "renders": renders,
            "numpy": np.__version__,
            "pillow": Image.__version__,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for split, size in sizes.items():
        rows = roster(paired, split)
        if len(rows) != size:
            raise ValueError("Image inventory")
        for i, f in parts(out, split, BLOCK if first else size):
            group = rows[i : i + BLOCK]
            source = renders[f.name]
            if not f.exists():
                sha = hashlib.sha256()
                values = []
                for _, name in group:
                    raw = Path(name).read_bytes()
                    sha.update(hashlib.sha256(raw).digest())
                    values.append(bands(raw))
                if sha.hexdigest() != source:
                    raise ValueError("Different renders")
                with f.open("xb") as stream:
                    np.save(stream, np.stack(values), allow_pickle=False)
                record_json(
                    f.with_suffix(".json"),
                    {
                        "count": len(group),
                        "renders": source,
                        "stamp": stamp,
                        "features": digest(f),
                    },
                )
            verify(f, len(group), source, stamp)
            files[f.name] = digest(f.with_suffix(".json"))
            print(split, i + len(group), flush=True)
    record_json(
        out / ("pilot.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "original", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
