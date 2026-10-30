#!/usr/bin/env python
"""Build chat-format SFT JSONL from harvest shards + renders + captions (thin wrapper over sewable.gen.data).

    python scripts/build_sft_data.py --shards data/harvest/shards --renders data/gcdmm/renders \
        --captions data/gcdmm/captions.jsonl --out data/sft/sft.jsonl [--config configs/sft_qwen3vl_8b.yaml]
    python scripts/build_sft_data.py --dry-run --out-dir /tmp/sft_dry      # offline, synthetic garments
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
