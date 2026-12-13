"""Measure the limits of shared multipliers on consecutive seam runs in references."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_runs import reduce_runs
from predict_stitch_program import digest, record_json
from run_ratio_bounds import common, feasible
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import decoded

from sewable.check.seamline import seam_line_residual

SETS = ("all", "smooth", "valid", "smooth_valid")


def turn(p, indices):
    worst = 0.0
    for name, i in indices:
        j = (i + 1) % len(p.panels[name].edges)
        if (name, j) not in indices:
            continue
        a = p.edge((name, i)).deriv(1.0)
        b = p.edge((name, j)).deriv(0.0)
        scale = np.linalg.norm(a) * np.linalg.norm(b)
        if scale <= 1e-10:
            return 180.0
        worst = max(worst, float(np.degrees(np.arccos(np.clip(a @ b / scale, -1, 1)))))
    return worst


def inspect(ref):
    p, g = reference(ref)
    _, groups = reduce_runs(decoded(p))
    rules = {}
    for c in g.constraints:
        if c.type not in ("gather", "ease", "seam_equal"):
            continue
        a, b = tuple(c.args["a"]), tuple(c.args["b"])
        rules[tuple(sorted((a, b)))] = (
            c.type,
            int(a > b) if c.type != "seam_equal" else 0,
            c.args.get("r", c.args.get("r_max")),
        )
    details = []
    for block in groups:
        if len(block) < 2:
            continue
        rows = []
        bad = 0
        for key in block:
            a, b = (p.edge(e).length() for e in key)
            k, side, r = rules[key]
            rows.append((a, b, k, side, r))
            bad += int(seam_line_residual(k, b if side else a, a if side else b, r) > 3)
        angle = turn(p, {e for key in block for e in key})
        constant = len({row[2:] for row in rows}) == 1
        z = {
            "blocks": 1,
            "mixed": int(not constant),
            "zero_tol": int(not feasible(rows, 1.0, 0.0)),
        }
        for percent in (100, 90, 80, 50):
            z[f"fail_{percent}"] = int(not feasible(rows, percent / 100))
        if z["fail_100"] > z["zero_tol"] or z["zero_tol"] > z["mixed"]:
            raise ValueError("Unexpected interval")
        details.append(
            {
                "block": block,
                "angle": angle,
                "smooth": int(angle <= 15.0),
                "valid": int(bad == 0),
                "bounds": common(rows, 0.8),
                "stats": z,
            }
        )
    results = {}
    for scope in SETS:
        eligible = [
            d["stats"]
            for d in details
            if scope == "all" or all(d[k] for k in scope.split("_"))
        ]
        metrics = {
            k: sum(r[k] for r in eligible)
            for k in (
                "blocks",
                "mixed",
                "zero_tol",
                "fail_100",
                "fail_90",
                "fail_80",
                "fail_50",
            )
        }
        results[scope] = {
            **metrics,
            **{"has_" + k: int(x > 0) for k, x in metrics.items()},
        }
    return results, details


def run(paired, refs, archive, out, first):
    meta, files = inputs(archive, "all", "audit_paired_runs")
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[
        "refs"
    ] != digest(refs):
        raise ValueError("Different reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(("audit_paired_runs", "run_ratio_bounds", "paired_runs")),
            },
            "paired": digest(paired / "paired.json"),
            "refs": digest(refs),
            "input": digest(archive / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    hashes = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        prev = checked(archive, files, i)
        z, details = inspect(ref)
        old = prev["values"]["native_old"]
        if len(details) != old["blocks"] or z["all"]["mixed"] != old["mixed_rule"]:
            raise ValueError("Wrong grouping")
        row = {
            "rank": i,
            "source": stamp,
            "input": files[f],
            "values": z,
            **{k: prev[k] for k in ("unseen", "population", "novel")},
        }
        record_json(
            out / f, json.loads(json.dumps({**row, "proof": details}, allow_nan=False))
        )
        rows.append(row)
        hashes[f] = digest(out / f)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing samples")
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m, fields in rows[0]["values"].items():
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r["values"][m][k] for r in group) for k in fields},
                }
            )
    finish(out, "first" if first else "all", hashes, {"ratios.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "archive", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
