"""Use the original E0 image and its own generated contours to predict a rule per seam."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from audit_seam_reach import PILOT
from audit_stitch_novelty import ARCHIVE, records
from compare_visible_repairs import pair
from fit_visual_mates import ARMS, SEEDS, VIEWS, Model, pack
from mate_image_features import describe, load, parts, protocol
from predict_stitch_program import digest, read, record_json
from probe_mate_length import Prefix
from score_visual_mates import decode

from sewable.gen.schema import text_to_pattern

MODELS = tuple(v + "_" + a for v in VIEWS for a in ARMS)


def context(p):
    """Order panels by name as in canonical expanded training targets."""
    contexts = []
    defaults = []
    for s in p.stitches:
        a, b = pair(s.a, s.b)
        if a[0] == b[0]:
            defaults.append(["seam_equal", list(a), list(b)])
            continue
        x, i = a
        y, j = b
        edge = p.edge(a)
        contexts.append(
            Prefix(
                x,
                y,
                i,
                j,
                len(p.panels[x].edges),
                len(p.panels[y].edges),
                int(s.flip),
                edge.kind,
                float(edge.length()),
            )
        )
    return contexts, defaults


def operation(x, outputs):
    (kind, first_long), value, _, _ = decode(x.length, *outputs)
    a, b = [x.first, x.i], [x.second, x.j]
    if kind == "seam_equal":
        return [kind, a, b]
    return [kind, a, b, value] if first_long else [kind, b, a, value]


def manifest(root, paired):
    raw = root / "pilot4b/geomonly/raw.jsonl"
    inputs = root / "sft/geomonly/sft.test.jsonl"
    if digest(raw) != ARCHIVE:
        raise ValueError("Unexpected archive")
    rows = []
    held = set()
    for i, (case, src) in enumerate(zip(records(raw), records(inputs), strict=True), 1):
        if (
            case["id"] != src["id"]
            or case["garment_id"] != src["garment_id"]
            or src["split"] != "test"
            or src["task"] != "img2pat"
            or src["design_id"] in held
        ):
            raise ValueError("Wrong E0 cohort")
        (image,) = src["images"]
        rows.append((i, case["text"], image))
        held.add(src["design_id"])
    if len(held) != 453:
        raise ValueError("Incomplete E0 cohort")
    for split in ("train", "val"):
        if any(
            x["design_id"] in held for x in records(paired / f"geometry.{split}.jsonl")
        ):
            raise ValueError("Archived design overlap")
    return rows, digest(inputs)


def images(rows, cache, stage):
    path = cache / (stage + ".npy")
    if not path.exists():
        h = hashlib.sha256()
        values = []
        for _, _, image in rows:
            raw = Path(image).read_bytes()
            h.update(hashlib.sha256(raw).digest())
            values.append(describe(raw))
        with path.open("xb") as f:
            np.save(f, np.stack(values), allow_pickle=False)
        record_json(
            path.with_suffix(".json"),
            {"renders": h.hexdigest(), "features": digest(path)},
        )
    if read(path.with_suffix(".json"))["features"] != digest(path):
        raise ValueError("Changed archive features")
    result = np.load(path, allow_pickle=False)
    return {i: v for (i, _, _), v in zip(rows, result, strict=True)}


def run(root, paired, features, fit, cache, out, pilot):
    torch.set_num_threads(1)
    binding = protocol(paired)
    if binding != read(features / "protocol.json"):
        raise ValueError("Different training features")
    if not cache.resolve().is_relative_to(
        Path.home().resolve()
    ) or not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Server home outputs only")
    rows, src = manifest(root, paired)
    cache.mkdir(parents=True, exist_ok=True)
    record_json(
        cache / "manifest.json",
        {"input": src, "archive": ARCHIVE, "features": binding, "pilot": list(PILOT)},
    )
    lookup = images([r for r in rows if r[0] in PILOT], cache, "pilot")
    if pilot:
        rows = [r for r in rows if r[0] in PILOT]
    else:
        lookup.update(images([r for r in rows if r[0] not in PILOT], cache, "rest"))
    imgs = torch.from_numpy(np.stack([lookup[i] for i, _, _ in rows]))
    train = torch.from_numpy(load(features, "train", pilot))
    imgs = ((imgs - train.mean(0)) / train.std(0).clamp_min(0.01)).clamp(-5, 5)
    cases = []
    for i, text, _ in rows:
        p = text_to_pattern(text)[0]
        contexts, defaults = ([], []) if p.meta["rejected"] else context(p)
        cases.append((i, contexts, defaults))
    ensemble = {m: [] for m in MODELS}
    hashes = {}
    inputs_hash = [
        digest(p.with_suffix(".json"))
        for s, n in (("train", len(train)), ("val", 128 if pilot else 500))
        for _, p in parts(features, s, n)
    ]
    with torch.no_grad():
        for seed in SEEDS[:1] if pilot else SEEDS:
            folder = fit / ("pilot" if pilot else str(seed))
            cfg = read(folder / "protocol.json")
            if (
                cfg["pilot"] != pilot
                or cfg["seed"] != seed
                or cfg["pairs"] != binding["paired"]
                or cfg["features"] != inputs_hash
                or cfg["code"]
                != digest(Path(__file__).with_name("fit_visual_mates.py"))
            ):
                raise ValueError("Unmatched model")
            vocab = {tuple(k): j + 1 for j, k in enumerate(cfg["vocab"])}
            packed, starts, _ = pack(
                [(i, [(x, None) for x in xs]) for i, xs, _ in cases], vocab, False
            )
            for m in MODELS:
                checkpoint = folder / m / "final.pt"
                info = read(checkpoint.with_name("done.json"))
                h = digest(checkpoint)
                if (
                    h != info["digest"]["final.pt"]
                    or info["seed"] != seed
                    or m != info["view"] + "_" + info["arm"]
                ):
                    raise ValueError("Wrong weights")
                hashes[str(seed) + "_" + m] = h
                model = Model(len(vocab))
                model.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)
                )
                model.eval()
                features_in = imgs if m.startswith("visual") else torch.zeros_like(imgs)
                ensemble[m].append(torch.stack(model(features_in, *packed)))
    preds = {m: torch.stack(vals).mean(0).numpy() for m, vals in ensemble.items()}
    if not all(np.isfinite(x).all() for x in preds.values()):
        raise ValueError("Invalid ensemble")
    out.mkdir(parents=True, exist_ok=False)
    result = []
    for rank, (i, xs, defaults) in enumerate(cases):
        row = {"rank": i, "self": len(defaults)}
        for m, matrix in preds.items():
            rules = defaults + [
                operation(x, matrix[:, k]) for k, x in enumerate(xs, int(starts[rank]))
            ]
            row[m] = sorted(rules, key=lambda op: pair(*op[1:3]))
        result.append(row)
    record_json(out / "predictions.json", result)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "weights": hashes,
            "archive": ARCHIVE,
            "manifest": src,
            "pilot": pilot,
            "predictions": digest(out / "predictions.json"),
            "images": [
                digest(cache / (k + ".json"))
                for k in (("pilot",) if pilot else ("pilot", "rest"))
            ],
        },
    )
    print(
        len(rows),
        "designs",
        sum(len(x) for _, x, _ in cases),
        "cross",
        sum(len(d) for _, _, d in cases),
        "self",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "features", "fit", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
