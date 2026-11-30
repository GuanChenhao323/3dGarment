"""Compare frozen seam predictions and source-coordinate records under broad damage."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_record_budget import choose
from test_frozen_seam_memory import read_view, sha
from test_rectangular_panel_repair import evaluate
from test_vertex_check_records import score


def run(root, output):
    cm, cp = read_view(root / "clean", 500)
    dm, dp = read_view(root / "pert", 500)
    if any(
        cm[k] != dm[k] for k in ("ids", "config_sha256", "adapter_sha256", "revision")
    ):
        raise ValueError("Different predictions")
    paths = [Path(m["records"]) for m in (cm, dm)]
    if any(sha(p) != m["records_sha256"] for p, m in zip(paths, (cm, dm), strict=True)):
        raise ValueError("Frozen inputs changed")
    output.mkdir(exist_ok=False, parents=True)
    arms = defaultdict(list)
    seen = set()
    with (
        paths[0].open() as clean,
        paths[1].open() as damage,
        (output / "cases.jsonl").open("x", buffering=1) as stream,
    ):
        for i, rid in enumerate(cm["ids"]):
            cr, dr = json.loads(next(clean)), json.loads(next(damage))
            if (
                cr["id"] != rid
                or dr["id"] != rid
                or cr["design_id"] != dr["design_id"]
                or cr["design_id"] in seen
            ):
                raise ValueError("Unmatched designs")
            seen.add(cr["design_id"])
            vc = dict(score(cr, dr))
            rc = evaluate(cr, dr, cp[i], dp[i])
            raw = rc["untouched"]
            if (
                raw["broken"] != vc["untouched"]["broken"]
                or raw["points"] != vc["untouched"]["points"]
                or abs(raw["error_sum"] - vc["untouched"]["abs_mm"]) > 1e-6
            ):
                raise ValueError("Different starting residuals")
            vc["budget"] = vc[choose(vc)]
            for mode in ("v2", "marked"):
                info = rc[mode].copy()
                info["abs_mm"] = info.pop("error_sum")
                info["bits"] = raw["quads"] + (
                    3 * vc["untouched"]["stitches"] if mode == "marked" else 0
                )
                vc[mode] = info
            rows = {}
            for mode, info in vc.items():
                rows[mode] = {
                    k: info[k]
                    for k in (
                        "bits",
                        "broken",
                        "recovered",
                        "recovered_gathers",
                        "lost",
                        "lost_gathers",
                        "clean_moves",
                        "points",
                        "abs_mm",
                    )
                }
                arms[mode].append(rows[mode])
            stream.write(
                json.dumps({"id": rid, "arms": rows}, default=lambda x: x.item()) + "\n"
            )
    with (output / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for mode, rows in arms.items():
            totals = Counter()
            for r in rows:
                totals.update(r)
            row = dict(
                arm=mode,
                designs=len(rows),
                **totals,
                mae_mm=totals["abs_mm"] / totals["points"],
            )
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)
    draws = np.random.default_rng(20261201).integers(500, size=(2000, 500))
    with (output / "paired.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "budget_minus_marked", "lo95", "hi95"])
        for col in ("recovered", "recovered_gathers", "lost", "clean_moves", "abs_mm"):
            diff = np.array(
                [
                    a[col] - b[col]
                    for a, b in zip(arms["budget"], arms["marked"], strict=True)
                ]
            )
            boot = diff[draws].sum(axis=1)
            value = diff.sum()
            if col == "abs_mm":
                points = np.array([r["points"] for r in arms["budget"]])
                boot /= points[draws].sum(axis=1)
                value /= points.sum()
            writer.writerow(
                [
                    "mae_mm" if col == "abs_mm" else col,
                    value,
                    *np.percentile(boot, [2.5, 97.5]),
                ]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.root, args.output)
