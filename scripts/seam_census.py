#!/usr/bin/env python
"""Seam census (E0 tool): distribution of plain-seam |ΔL| and the fractions beyond 1 mm and 3 mm.

    python scripts/seam_census.py --loader aipparel --inputs /data/baselines/aipparel/out --glob '*.json' --out census_aipparel
    python scripts/seam_census.py --loader ours --inputs /data/sewable/harvest --out census_gt
    python scripts/seam_census.py --spec-dir /data/GarmentCodeData_v2 --limit 5000 --out census_gcd
    python scripts/seam_census.py --synthetic 30 --out /tmp/census_demo

Writes <out>/seam_census.csv (one row per stitch) and <out>/census_summary.json. Baseline stitches are evaluated as
plain seams (their intent is not declared); ground truth uses the harvested constraint graph when present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="seam census")
    ap.add_argument("--loader", default="ours", help="ours | aipparel | sewformer | sewingldm | chatgarment | garmentx | garmentgpt | patterngsl")
    ap.add_argument("--inputs", default=None, help="directory of outputs")
    ap.add_argument("--glob", default=None)
    ap.add_argument("--spec-dir", default=None, help="GarmentCode *_specification.json tree")
    ap.add_argument("--synthetic", type=int, default=0, help="N synthetic clean garments (demo)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default=None, help="source label in the CSV")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from sewable.eval.protocols import iter_patterns
    from sewable.eval.report import write_csv, write_json
    from sewable.eval.sewability import census_summary, seam_rows
    if a.synthetic:
        src = {"synthetic": {"n": a.synthetic}}
    elif a.spec_dir:
        src = {"spec_dir": a.spec_dir}
    elif a.inputs:
        src = {"dir": a.inputs, "loader": a.loader}
        if a.glob:
            src["glob"] = a.glob
    else:
        ap.error("give --inputs, --spec-dir or --synthetic")
    if a.limit:
        src["limit"] = a.limit
    name = a.name or a.loader
    rows, n_fail = [], 0
    for it in iter_patterns(src):
        if it["pattern"] is None:
            n_fail += 1
            continue
        rows += seam_rows(it["pattern"], it["graph"], name)
    out = Path(a.out)
    s = census_summary(rows)
    s["n_load_fail"] = n_fail
    write_csv(out / "seam_census.csv", rows)
    write_json(out / "census_summary.json", s)
    print(json.dumps({k: s.get(k) for k in ("n_patterns", "n_plain", "frac_plain_gt_1mm", "frac_plain_gt_3mm", "dL_p95_mm", "n_load_fail")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
