#!/usr/bin/env python
"""Build chat-format SFT JSONL from harvest shards + renders + captions (thin wrapper over sewable.gen.data).

    python scripts/build_sft_data.py --shards data/harvest/shards --renders data/gcdmm/renders \
        --captions data/gcdmm/captions.jsonl --out data/sft/sft.jsonl [--config configs/sft_qwen3vl_8b.yaml]
    python scripts/build_sft_data.py --dry-run --out-dir /tmp/sft_dry      # offline, synthetic garments

Perturbed geo2con input (D-002): --perturb-geometry [--perturb-seam-err 2 10 --perturb-vertex-noise 3
--perturb-p-stitch 0.5 --perturb-noise uniform --perturb-seed 0]; flags override `data_build.perturb_geometry`.
Target types (D-005): --exclude-types grain fold (default) / --exclude-types none, --target-types ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sewable.gen.data import build_sft_jsonl, dry_run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards")
    ap.add_argument("--renders")
    ap.add_argument("--captions")
    ap.add_argument("--out", default="data/sft/sft.jsonl")
    ap.add_argument("--config", help="YAML with a `data_build:` section (task mixture, limit, ...)")
    ap.add_argument("--edits", help="edit pairs JSONL {source_id, target_id, instruction}")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="synthetic garments, matplotlib renders, no data needed")
    ap.add_argument("--out-dir", default="sft_dry_run")
    ap.add_argument("--n", type=int, default=40, help="dry-run garment count")
    ap.add_argument("--perturb-geometry", action="store_true",
                    help="perturb the geo2con input geometry (seam-length errors + vertex noise; targets unchanged)")
    ap.add_argument("--perturb-seam-err", type=float, nargs=2, metavar=("LO", "HI"), help="seam error range, mm")
    ap.add_argument("--perturb-vertex-noise", type=float, metavar="MM", help="vertex noise bound, mm")
    ap.add_argument("--perturb-p-stitch", type=float, help="probability that a stitch gets a seam error")
    ap.add_argument("--perturb-noise", choices=("uniform", "gaussian"))
    ap.add_argument("--perturb-seed", type=int)
    ap.add_argument("--gcd-index", nargs="+", help="harvest_index.jsonl file(s) with garment `dir`: images from the GCD folders")
    ap.add_argument("--target-types", nargs="+", help="constraint types allowed in targets (default: all ten)")
    ap.add_argument("--exclude-types", nargs="+",
                    help="constraint types dropped from targets (default: grain fold; 'none' keeps all)")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        import yaml
        with open(a.config) as fh:
            cfg = (yaml.safe_load(fh) or {}).get("data_build", {}) or {}
    if a.edits:
        cfg["edits_jsonl"] = a.edits
    if a.limit:
        cfg["limit"] = a.limit
    pg = cfg.get("perturb_geometry")
    pg = {"enabled": pg} if isinstance(pg, bool) else dict(pg or {})
    for key, val in (("enabled", True if a.perturb_geometry else None), ("seam_err_mm", a.perturb_seam_err),
                     ("vertex_noise_mm", a.perturb_vertex_noise), ("p_stitch", a.perturb_p_stitch),
                     ("noise", a.perturb_noise), ("seed", a.perturb_seed)):
        if val is not None:
            pg[key] = val
    if pg:
        cfg["perturb_geometry"] = pg
    if a.gcd_index:
        cfg["gcd_index"] = a.gcd_index
    if a.target_types:
        cfg["target_types"] = a.target_types
    if a.exclude_types:
        cfg["exclude_types"] = [] if [t.lower() for t in a.exclude_types] == ["none"] else a.exclude_types
    if a.dry_run:
        stats = dry_run(a.out_dir, n=a.n, cfg=cfg)
    else:
        if not a.shards:
            ap.error("--shards is required (or use --dry-run)")
        stats = build_sft_jsonl(a.shards, a.renders, a.captions, a.out, cfg)
    stats.pop("cfg", None)
    print(json.dumps(stats, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
