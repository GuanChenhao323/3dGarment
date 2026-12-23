"""Build the independent S74 prefix required by the exact scoring replay."""

import argparse
from pathlib import Path

import torch

from experiments.structure import grade_port_neighborhood as original


def run(features, root, paired, refs):
    original.private(root)
    torch.set_num_threads(1)
    out = root / original.STUDY
    if not (out / "first/done.json").exists():
        original.run(features, root, paired, refs, True, False)
    original.base.check(out, "first")
    stamp = out / "protocol.json"
    if original.read(stamp) != original.protocol(features, paired, refs):
        raise ValueError("Changed original protocol")
    ids = range(1, 350)
    for i, r in zip(ids, original.rows(features, root, paired, refs, ids), strict=True):
        if i != r["rank"]:
            raise ValueError("Changed case order")
        obj = {**r, "source": original.digest(stamp)}
        f = out / f"case_{i:03d}.json"
        if f.exists():
            if original.read(f) != obj:
                raise ValueError("Prefix drift")
        else:
            original.record_json(f, obj)
    print("Verified", len(ids), "original cases", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
