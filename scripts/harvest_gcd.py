#!/usr/bin/env python
"""Harvest constraint graphs from GarmentCodeData (R1) and build dataset shards (E0 spike).

    python scripts/harvest_gcd.py harvest --config configs/harvest.yaml [--limit-dir DIR] [--workers N]
    python scripts/harvest_gcd.py shards  --config configs/harvest.yaml
    python scripts/harvest_gcd.py check-targets [--config ...]      # which TARGETS resolve on the installed pygarment
    python scripts/harvest_gcd.py demo --out /tmp/harvest_demo      # offline: FakePygarment + synthetic GCD tree
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _cfg(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    repo = (cfg.get("paths") or {}).get("garmentcode_repo")
    if repo and Path(repo).exists():
        sys.path.insert(0, str(repo))
    return cfg


def cmd_harvest(a):
    from sewable.harvest.reinstantiate import harvest_directory
    cfg = _cfg(a.config)
    paths = cfg.get("paths", {})
    src = a.limit_dir or paths["gcd_root"]
    out = a.out or paths["harvest_out"]
    s = harvest_directory(src, out, workers=a.workers or int(cfg.get("workers", 1)),
                          pygarment=a.backend or cfg.get("backend", "auto"),
                          tol_mm=float(cfg.get("consistency", {}).get("tol_mm", 0.5)), overwrite=a.overwrite,
                          selected_subset=a.selected_subset)
    print(json.dumps(s, indent=1))


def cmd_reflag(a):
    from sewable.harvest.reinstantiate import reflag_directory
    cfg = _cfg(a.config)
    print(json.dumps(reflag_directory(a.out or (cfg.get("paths") or {})["harvest_out"]), indent=1, default=str))


def cmd_shards(a):
    from sewable.harvest.dataset import build_shards
    cfg = _cfg(a.config)
    paths = cfg.get("paths", {})
    split = dict(cfg.get("split", {}))
    split.setdefault("pygarment", a.backend or cfg.get("backend", "auto"))
    split.setdefault("workers", a.workers or int(cfg.get("workers", 1)))
    split.setdefault("tol_mm", float(cfg.get("consistency", {}).get("tol_mm", 0.5)))
    s = build_shards(a.limit_dir or paths["gcd_root"], a.out or paths["shards_out"], split)
    print(json.dumps({k: v for k, v in s.items() if k != "shards"}, indent=1, default=str))


def cmd_check_targets(a):
    from sewable.harvest.hooks import TARGETS, HarvestUnavailable, import_pygarment, resolve_target
    _cfg(a.config)
    if a.backend == "fake":
        from sewable.harvest.stub import FakePygarment
        pyg = FakePygarment()
    else:
        pyg = import_pygarment()
    print(f"backend {getattr(pyg, '__name__', pyg)} {getattr(pyg, '__version__', '?')}")
    ok = True
    for key, spec in TARGETS.items():
        if key.startswith("_"):
            continue
        try:
            resolve_target(pyg, key)
            print(f"  ok       {key:16s} {spec['path']}")
        except HarvestUnavailable as exc:
            ok = False
            print(f"  MISSING  {key:16s} {spec['path']}  ({exc})")
    sys.exit(0 if ok else 1)


def cmd_demo(a):
    from sewable.harvest.dataset import build_shards
    from sewable.harvest.reinstantiate import harvest_directory
    from sewable.harvest.stub import write_fake_gcd
    out = Path(a.out)
    write_fake_gcd(out / "gcd", n_designs=a.n, n_random_bodies=max(2, a.n // 3), seed=0)
    print(json.dumps(harvest_directory(out / "gcd", out / "harvest", pygarment="fake"), indent=1))
    s = build_shards(out / "gcd", out / "shards", {"harvested_dir": str(out / "harvest"),
                                                   "fractions": {"train": 0.6, "val": 0.2, "test": 0.2}})
    print(json.dumps({k: s[k] for k in ("n_samples", "n_dropped", "per_split", "constraint_counts", "consistency", "leak_check")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("harvest", cmd_harvest), ("shards", cmd_shards), ("reflag", cmd_reflag),
                     ("check-targets", cmd_check_targets), ("demo", cmd_demo)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--config", default=str(ROOT / "configs" / "harvest.yaml"))
        p.add_argument("--backend", default=None, help="auto | pygarment | fake | none")
        p.add_argument("--workers", type=int, default=None)
        p.add_argument("--out", default=None)
        p.add_argument("--limit-dir", default=None, help="harvest only this sub-folder of the GCD tree")
        p.add_argument("--n", type=int, default=9, help="demo: number of synthetic designs")
        p.add_argument("--overwrite", action="store_true", help="harvest: replace existing output files (D-012)")
        p.add_argument("--selected-subset", action="store_true",
                       help="harvest: hand-picked garment set; record the D-019 batch unit check as skipped instead "
                            "of raising (the check stays fatal otherwise)")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
