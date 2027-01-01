"""Remove the serialization-order bit before collecting panel-local roles."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_role_cycles as ordered

STUDY = "draw_physical_cycles"
SPEC = Path("docs/physical-cycles.md")
reg = ordered.reg
height = ordered.height


def normalize(keys, vocab, bank):
    # Lift the code from the supplied stitch order into sorted address order.
    out = []
    lookup = []
    for k, options in zip(keys, vocab, strict=True):
        group = []
        for v in options:
            variants = bank[len(lookup)]
            if len(k) == 1 or not v:
                lookup.append(variants)
                group.append(v)
                continue
            group.append(tuple((i, j, f % 2) for i, j, f in v))
            rows = []
            for codes, logs, n in variants:
                changed = [
                    c if not c or f < 2 else c + 1 if c % 2 else c - 1
                    for c, (_, _, f) in zip(codes, v, strict=True)
                ]
                rows.append((changed, logs, n))
            lookup.append(rows)
        out.append(group)
    if len(lookup) != len(bank):
        raise ValueError("Different layout vocabulary")
    return out, lookup


def domains(features, data, serial, plain, paired, m):
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, 10000)
    protocol = read(data / "protocol.json")["files"]
    if any(digest(data / k) != protocol[k] for k in ("shapes.npz", "program.npy")):
        raise ValueError("Training drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as shap:
        bank, width, parent, t, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            shap["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if reg.compact([keys, vocab, bank, width, parent.tolist(), stats]) != reg.compact(
        [m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")]
    ):
        raise ValueError("Vocabulary drift")
    options, roles = normalize(keys, vocab, bank)
    physical = ordered.dec.Search(keys, options)
    original = ordered.dec.Search(keys, vocab)
    if (physical.A != original.A).nnz or not np.array_equal(
        physical.classes, original.classes
    ):
        raise ValueError("Changed cover")
    result = [
        ordered.core.Domain(physical, roles, t["typed"].numpy(), b)
        for b in (False, True)
    ]
    for domain in result:
        if not np.array_equal(domain.parent, parent.numpy()):
            raise ValueError("Option indexing")
        # Only witness constraints are normalized. Emit the original ordered stitches.
        domain.search = original
    print("physical", *[len(v.support) for v in result], flush=True)
    return result


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, pair = height.load_bank(
        root, features, data, serial, plain, tower, cells, ordered.FIT
    )
    if pair != digest(paired / "paired.json"):
        raise ValueError("Wrong pairing")
    ds = domains(features, data, serial, plain, paired, m)
    raw, merged = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "protocol": digest(ordered.SPEC),
        "modules": [digest(Path(k.__file__)) for k in (height, ordered, ordered.core)],
        "archives": {"height_draw": ordered.OLD},
        "fit": ordered.FIT,
        "paired": pair,
    }

    def process(i, items, sig):
        return ordered.generate(
            ds, m["bank"], raw[i - 1], merged[i - 1], items[0]["plans"]["height"]
        )

    ordered.store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.fit.ARGS:
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
