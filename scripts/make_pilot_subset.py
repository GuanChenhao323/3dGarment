#!/usr/bin/env python
"""Build a small GCD pilot tree of symlinks (no data copied) for harvest / census smoke runs.

    python scripts/make_pilot_subset.py --gcd-root /home/nvme04/datasets/garment/garmentcode-v2/data \
        --batch garments_5000_0 --n-per-body 100 --seed 0 --out ~/cache/gcd_pilot200

The shared dataset is read-only and large, so pilots link to it instead of copying. Selection is
`random.Random(seed).sample` over the sorted design folders of each body kind, so the set is reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gcd-root", required=True)
    ap.add_argument("--batch", default="garments_5000_0")
    ap.add_argument("--kinds", default="default_body,random_body")
    ap.add_argument("--n-per-body", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src = Path(a.gcd_root) / a.batch
    out = Path(os.path.expanduser(a.out))
    chosen = {}
    for kind in a.kinds.split(","):
        ids = sorted(d.name for d in (src / kind).iterdir() if d.is_dir() and d.name.startswith("rand_"))
        pick = random.Random(a.seed).sample(ids, min(a.n_per_body, len(ids)))
        (out / kind).mkdir(parents=True, exist_ok=True)
        for i in pick:
            dst = out / kind / i
            if not dst.exists():
                dst.symlink_to(src / kind / i)
        chosen[kind] = sorted(pick)
    (out / "pilot_manifest.json").write_text(json.dumps(
        {"gcd_root": str(a.gcd_root), "batch": a.batch, "seed": a.seed, "n_per_body": a.n_per_body, "ids": chosen}, indent=1))
    print({k: len(v) for k, v in chosen.items()})


if __name__ == "__main__":
    main()
