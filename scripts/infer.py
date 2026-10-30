#!/usr/bin/env python
"""Generate a pattern with a fine-tuned Qwen3-VL (thin wrapper over sewable.gen.infer.generate).

    python scripts/infer.py --image photo.png --adapter runs/sft_qwen3vl_8b/final --out out/  [--backend vllm]
    python scripts/infer.py --text "a gathered midi skirt" --config configs/sft_qwen3vl_8b.yaml --out out/
    python scripts/infer.py --replay generations.txt --out out/          # post-process saved model output
Writes <name>.pattern.json, <name>.constraints.json, <name>.raw.txt and <name>.info.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sewable.gen.infer import InferConfig, generate  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--text")
    ap.add_argument("--geometry", help="SGSL geometry file (constraint-only task)")
    ap.add_argument("--config", help="YAML with an `infer:` section")
    ap.add_argument("--backend", choices=["transformers", "vllm", "replay"])
    ap.add_argument("--model-id")
    ap.add_argument("--adapter")
    ap.add_argument("--replay", help="file with raw model output (backend=replay)")
    ap.add_argument("--compact-mirror", action="store_true")
    ap.add_argument("--no-constrained", action="store_true")
    ap.add_argument("--no-solve", action="store_true")
    ap.add_argument("--out", default="gen_out")
    ap.add_argument("--name", default="generated")
    a = ap.parse_args(argv)
    cfg = InferConfig.make(a.config) if a.config else InferConfig()
    if a.backend:
        cfg.backend = a.backend
    if a.model_id:
        cfg.model_id = a.model_id
    if a.adapter:
        cfg.adapter = a.adapter
    if a.replay:
        cfg.backend, cfg.raw_output = "replay", Path(a.replay).read_text()
    cfg.compact_mirror = cfg.compact_mirror or a.compact_mirror
    cfg.constrained = cfg.constrained and not a.no_constrained
    cfg.solve = cfg.solve and not a.no_solve
    geo = Path(a.geometry).read_text() if a.geometry else None
    text = a.text
    if cfg.backend == "replay" and not (a.image or a.text or geo):
        text = "(replay)"
    pattern, graph, info = generate(image=a.image, text=text, cfg=cfg, geometry_text=geo)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pattern.save(out / f"{a.name}.pattern.json")
    graph.save(out / f"{a.name}.constraints.json")
    (out / f"{a.name}.raw.txt").write_text(info.pop("raw", ""))
    info.pop("unsolved_pattern", None)
    (out / f"{a.name}.info.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: info[k] for k in ("task", "rejected", "n_panels", "n_stitches", "constraints", "solver")
                      if k in info}, indent=1, default=str))
    for p in info.get("problems", [])[:20]:
        print("problem:", p)
    return 1 if info.get("rejected") else 0


if __name__ == "__main__":
    sys.exit(main())
