#!/usr/bin/env python
"""Rebuild of the 24-run local/global repair comparison archived in reports/panjiayin/local_global/.

The original execution script was not recovered (see that folder's sources.json). This script re-implements the
protocol as recorded there: synthetic bodice_case / bodice_ease_case, stitch 0 or 1, side a, +2/5/10 mm via
inject_seam_error, SolverConfig(move_budget='fail', max_move_mm=5), local_first True vs False. Points are vertices
plus interior control points; untouched = points not changed by the injection; moved = displacement > 0.01 mm.

    python scripts/panjiayin/reproduce_local_global.py --out /abs/new_dir
    python scripts/panjiayin/reproduce_local_global.py --out ... --compare reports/panjiayin/local_global/summary.csv

With --compare, every numeric column of the archived CSV is checked against the rebuild (abs tol 1e-6 mm for
geometry; residuals compared only as "both < 1e-3 mm", since they are numerical noise at 1e-5..1e-11 mm).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sewable.core.synth import inject_seam_error  # noqa: E402
from sewable.solver import SolverConfig, accepted, residuals, solve  # noqa: E402
from sewable.solver.fixtures import bodice_case, bodice_ease_case  # noqa: E402

COLS = ["family", "stitch", "noise_mm", "method", "accepted", "reason", "max_abs_residual", "error_mean_mm",
        "error_max_mm", "movement_max_mm", "untouched_moved_count", "untouched_count", "untouched_move_mean_mm",
        "untouched_move_max_mm"]


def pts(p):
    out = {}
    for n in sorted(p.panels):
        pan = p.panels[n]
        for i, v in enumerate(pan.vertices):
            out[(n, "v", i, 0)] = np.asarray(v, float)
        for e, edge in enumerate(pan.edges):
            for k, c in enumerate(edge.pts[1:-1]):
                out[(n, "c", e, k)] = np.asarray(c, float)
    return out


def run():
    rows = []
    for fam, fn in (("bodice", bodice_case), ("ease", bodice_ease_case)):
        for st in (0, 1):
            for nz in (2, 5, 10):
                clean, g = fn()
                inp = inject_seam_error(clean, st, nz)
                C, I = pts(clean), pts(inp)
                keys = sorted(C)
                unt = [k for k in keys if np.linalg.norm(I[k] - C[k]) <= 1e-9]
                for method, lf in (("local", True), ("global", False)):
                    r = solve(inp, g, SolverConfig(move_budget="fail", max_move_mm=5, local_first=lf))
                    O = pts(r.pattern)
                    err = np.array([np.linalg.norm(O[k] - C[k]) for k in keys])
                    mov = np.array([np.linalg.norm(O[k] - I[k]) for k in keys])
                    mu = np.array([np.linalg.norm(O[k] - I[k]) for k in unt])
                    rows.append(dict(family=fam, stitch=st, noise_mm=nz, method=method, accepted=bool(accepted(r)),
                                     reason=r.reason,
                                     max_abs_residual=max(abs(v) for v in residuals(r.pattern, g).values()),
                                     error_mean_mm=err.mean(), error_max_mm=err.max(), movement_max_mm=mov.max(),
                                     untouched_moved_count=int((mu > 0.01).sum()), untouched_count=len(unt),
                                     untouched_move_mean_mm=mu.mean(), untouched_move_max_mm=mu.max()))
    return rows


def compare(rows, path):
    old = {(r["family"], int(r["stitch"]), int(r["noise_mm"]), r["method"]): r for r in csv.DictReader(open(path))}
    bad = []
    for r in rows:
        o = old[(r["family"], r["stitch"], r["noise_mm"], r["method"])]
        for c in COLS[4:]:
            a, b = r[c], o[c]
            if c in ("accepted", "reason"):
                ok = str(a) == b
            elif c == "max_abs_residual":
                ok = a < 1e-3 and float(b) < 1e-3
            elif c.endswith("count"):
                ok = int(a) == int(b)
            else:
                ok = abs(float(a) - float(b)) <= 1e-6
            if not ok:
                bad.append((r["family"], r["stitch"], r["noise_mm"], r["method"], c, a, b))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = run()
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    if a.compare:
        bad = compare(rows, a.compare)
        (out / "compare.json").write_text(json.dumps({"archived": a.compare, "rows": len(rows),
                                                      "cells_checked": len(rows) * (len(COLS) - 4),
                                                      "mismatches": bad}, indent=1, default=str))
        print(f"{len(rows)} rows, {len(bad)} mismatching cells")
        return 1 if bad else 0
    print(f"{len(rows)} rows written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
