#!/usr/bin/env python
"""E4 simulation-success reliability: threshold sweeps, seeds, simulators, SPR association.

    python scripts/eval_e4.py --config configs/eval_e4.yaml [--out DIR] [--synthetic]

--synthetic runs the harness offline on sewable.core.synth garments (smoke test, not a result).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "eval_e4.yaml"))
    ap.add_argument("--out", default=None, help="override out_dir")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke test on synthetic garments")
    a = ap.parse_args(argv)
    from sewable.eval.protocols import load_config, run_e4_reliability
    cfg = load_config(a.config) if Path(a.config).exists() else {}
    if a.out:
        cfg["out_dir"] = a.out
    if a.synthetic:
        cfg["synthetic"] = True
    res = run_e4_reliability(cfg)
    print(f"wrote {res['out_dir']}/summary.md")
    for m in res["messages"]:
        print("  -", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
