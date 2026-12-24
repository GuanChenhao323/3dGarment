"""Replay conditional amount regression with registered cell features on the same renders."""

import argparse
import hashlib
from pathlib import Path

import torch
import train_image_amount as cells

from experiments.structure import conditional_image_amount as parent

old = parent.old
model = parent.model
base = parent.base
STUDY = "conditional_cells"
SPEC = Path("docs/conditional-image-source.md")


def paired_inputs(features, original, cfg):
    from project_frozen_vision import __file__ as project

    if features.resolve() == original.resolve() or old.read(features / "protocol.json")[
        "code"
    ] != old.digest(Path(project)):
        raise ValueError("Expected two distinct sources")
    matched = {
        s: cells.blocks(features, original, s, cfg["paired"]) for s in ("train", "val")
    }
    train, val = [
        torch.from_numpy(cells.images(original, s, False)) for s in ("train", "val")
    ]
    if train.shape != (10000, 1440) or val.shape != (500, 1440):
        raise ValueError("Unexpected cells")
    pars = cells.stats(train)
    return matched, cells.standard(train, pars), cells.standard(val, pars)


def same(x, y):
    if len(x) != len(y):
        raise ValueError("Count changed")
    for a, b in zip(x, y, strict=True):
        if any(a[k] != b[k] for k in ("n", "stitch", "side")):
            raise ValueError("Address or neighborhood changed")
        if any(
            a["values"][k] != b["values"][k]
            for k in ("geometry", "original", "lookup", "fixed")
        ):
            raise ValueError("Nonvisual prediction changed")


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    root,
    paired,
    original,
    small,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old.private(root)
    size = "small" if small else "full"
    out = root / STUDY / size
    projected = root / parent.STUDY / size
    other = old.read(projected / "protocol.json")
    net, x, cfg = base.backbone(features, data, serial, plain, "train")
    _, val, meta = base.backbone(features, data, serial, plain, "val")
    free, short = base.load(prior, cfg, plain, relations, fit)

    def sha(z):
        return hashlib.sha256(z.numpy().tobytes()).hexdigest()

    if (
        cfg != meta
        or short != small
        or cfg["paired"] != old.digest(paired / "paired.json")
        or other["weights"]
        != [old.digest(p / "done.json") for p in (plain, relations, fit, prior)]
        or other["code"] != old.digest(Path(parent.__file__))
        or other["spec"] != old.digest(parent.SPEC)
        or other["paired"] != cfg["paired"]
        or other["images"] != [sha(x), sha(val)]
        or other["small"] != small
    ):
        raise ValueError("Projected baseline mismatch")
    blocks, img, queries = paired_inputs(features, original, cfg)
    print("Verified image blocks", len(blocks["train"]), len(blocks["val"]), flush=True)
    part = "first" if small else "all"
    old.base.check(projected, part)
    receipt = projected / part / "done.json"
    idx = old.read(receipt)["files"]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "protocol": other["spec"],
        "paired": cfg["paired"],
        "small": small,
        "image_code": old.digest(Path(cells.__file__)),
        "features": [sha(img), sha(queries)],
        "blocks": blocks,
        "parent": old.digest(projected / "protocol.json"),
        "projected": old.digest(receipt),
    }
    if not small:
        pilot = out.parent / "small"
        old.base.check(pilot, "first")
        prev = old.read(pilot / "protocol.json")
        if not prev["small"] or any(
            prev[k] != v
            for k, v in stamp.items()
            if k not in ("parent", "projected", "small")
        ):
            raise ValueError("Different pilot")
        stamp["pilot"] = old.digest(pilot / "first/done.json")
    if not published:
        out.mkdir(parents=True, exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed source")
    arc = [(root / k, old.bind(root / k, h)) for k, h in parent.parent.ARCHIVES.items()]
    bank = parent.fit_bank(net, x, cfg, data, relations, plain, free["free"], small)
    # Only the residual feature matrix changes. Geometry still uses x, never img.
    bank.x = img.numpy().astype(float)
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [ix[f"case_{i:03d}.json"] for _, ix in arc]
            plans, raw = [old.checked(p, ix, i) for p, ix in arc]
            prev = old.checked(projected, idx, i)
            if raw["input"] != sig[0] or prev["input"] != sig:
                raise ValueError("Changed inputs")
            pred = parent.predict(
                bank, queries[i - 1].numpy().astype(float), plans, raw
            )
            same(pred, prev["pred"])
            rows.append({"rank": i, "input": sig, "pred": pred})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        if small:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "root",
        "paired",
        "original",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--small", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
