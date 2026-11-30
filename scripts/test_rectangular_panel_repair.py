"""Grade source panel marks and geometry-only controls under the existing sparse protocol."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import require_topology
from infer_shared_construction_factors import oriented_lengths
from measure_secondary_gather_edit import decode
from repair_rectangular_panels import repair, save_panel_marks
from score_repair_geometry import samples
from sewable.gen.schema import text_to_pattern
from sewable.check.seamline import seam_line_residual
from test_frozen_seam_memory import (
    evaluate_view,
    mark,
    nearest_cell,
    parsed,
    read_view,
    sha,
    write_records,
)


def geometry_decisions(original, incoming, mode):
    """Give each observed join a target from geometry alone, in short-side units."""
    out = {}
    for key, (a, b) in incoming.items():
        if key[0] >= key[1]:
            continue
        x, y = original[key]
        if min(x, y, a, b) <= 0:
            continue
        z = math.log2(x / y)
        if mode == "equal_geometry":
            z = 0
        elif mode in ("ratio_3bit_geometry", "indicate_equal_geometry"):
            # Code 7 is available because residues span 0..6. A record needs three bits.
            code = (
                7 if mode == "indicate_equal_geometry" and abs(x - y) <= 3 else mark(z)
            )
            z = 0.0 if code == 7 else nearest_cell(math.log2(a / b), code)
        if z == 0:
            op = ["seam_equal", *key]
        else:
            sides = key if z > 0 else key[::-1]
            op = ["gather", *sides, 2 ** abs(z)]
        la, lb = incoming[tuple(op[1]), tuple(op[2])]
        out[key] = (
            op,
            seam_line_residual(op[0], la, lb, op[3] if len(op) > 3 else None) > 3,
        )
    return out


def evaluate(cr, dr, cp, dp, *, controls=False):
    cg, dg = [json.loads(r["geometry_text"]) for r in (cr, dr)]
    marks = save_panel_marks(cg)
    assumed = dict.fromkeys(save_panel_marks(dg), True)
    source = write_records(oriented_lengths(cg), parsed(cp))
    decisions = evaluate_view(oriented_lengths(dg), parsed(dp), source)
    received = text_to_pattern(dp["text"], geometry_text=dr["geometry_text"])[0]
    if cr["messages"][-1] != dr["messages"][-1]:
        raise ValueError("Different program")
    truth = cr["messages"][-1]["content"][0]["text"]
    native, graph = decode(truth, cr["geometry_text"])
    raw, _ = decode(truth, dr["geometry_text"])
    original, incoming = samples(native), samples(raw)
    same = not received.meta["rejected"]
    if same:
        try:
            require_topology(raw, received)
        except ValueError:
            same = False
        else:
            same = np.allclose(samples(received), incoming, rtol=0, atol=1e-6)
    cv, dv = valid_seams(native, graph)[0], valid_seams(raw, graph)[0]
    declarations = relations(truth)
    gathers = {
        k for k, ops in declarations.items() if len(ops) == 1 and ops[0][0] == "gather"
    }
    intact = np.linalg.norm(incoming - original, axis=1) <= 1e-6
    rows = {}
    if controls:
        plain = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
        require_topology(raw, plain)
        if plain.meta["rejected"] or not np.allclose(
            samples(plain), incoming, rtol=0, atol=1e-6
        ):
            raise ValueError("Geometry-only decoder changed received paper")
    arms = (
        (
            "untouched",
            "marked",
            "equal_geometry",
            "ratio_3bit_geometry",
            "indicate_equal_geometry",
            "ratio_full_geometry",
        )
        if controls
        else ("untouched", "shape_only", "all_quads", "v2", "marked")
    )
    for name in arms:
        p, moves = raw, []
        if name.endswith("_geometry"):
            dec = geometry_decisions(oriented_lengths(cg), oriented_lengths(dg), name)
            p, moves = repair(plain, dec, marks)
        elif name != "untouched" and same:
            dec = decisions["v2" if name == "v2" else "geometry_mod"]
            p, moves = repair(
                received,
                dec,
                assumed if name == "all_quads" else marks,
                shape_only=name == "shape_only",
            )
        passed = valid_seams(p, graph)[0] if moves else dv
        gained, lost = (cv - dv) & passed, (cv & dv) - passed
        err = np.linalg.norm(samples(p) - original, axis=1)
        dirty_moves = sum(
            np.linalg.norm(native.panels[n].vertices[v] - raw.panels[n].vertices[v])
            > 1e-6
            for n, v in moves
        )
        rows[name] = dict(
            garments=1,
            quads=len(marks),
            rectangles=sum(marks.values()),
            broken=len(cv - dv),
            moved=len(moves),
            edited=int(bool(moves)),
            recovered=len(gained),
            lost=len(lost),
            lost_gathers=len(lost & gathers),
            recovered_gathers=len(gained & gathers),
            dirty_moves=int(dirty_moves),
            clean_moves=len(moves) - int(dirty_moves),
            points=len(err),
            error_sum=float(err.sum()),
            intact_over_1mm=int((intact & (err > 1)).sum()),
            exact=int(np.max(err) < 1e-6),
        )
    return rows


def aggregate(group, rows):
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    for arm in rows[0]:
        total = Counter()
        for r in rows:
            total.update(r[arm])
        n = np.array([r[arm]["points"] for r in rows])
        delta = np.array(
            [r[arm]["error_sum"] - r["untouched"]["error_sum"] for r in rows]
        )
        low, high = np.percentile(
            delta[draws].sum(axis=1) / n[draws].sum(axis=1), [2.5, 97.5]
        )
        yield dict(
            group=group,
            arm=arm,
            **total,
            mae_mm=total["error_sum"] / n.sum(),
            diff_mm=delta.sum() / n.sum(),
            lo95=low,
            hi95=high,
        )


def run(root, out, limit, controls=False):
    out.mkdir(exist_ok=False, parents=True)
    summary, provenance = [], {}
    previous = set()
    for view, base, clean, damaged, n in (
        (
            "replication",
            root / "paired_replication128",
            "pred_clean",
            "pred_sparse",
            128,
        ),
        ("original", root, "clean", "sparse", 500),
    ):
        cm, cp = read_view(base / clean, n)
        dm, dp = read_view(base / damaged, n)
        if any(
            cm[k] != dm[k]
            for k in ("ids", "adapter_sha256", "config_sha256", "revision")
        ):
            raise ValueError("Different view manifests")
        groups = {}
        designs = set()
        with (
            Path(cm["records"]).open() as c,
            Path(dm["records"]).open() as d,
            (out / (view + ".jsonl")).open("x", buffering=1) as f,
        ):
            for i, rid in enumerate(cm["ids"][:limit]):
                cr, dr = json.loads(next(c)), json.loads(next(d))
                design = cr["design_id"]
                if (
                    cr["id"] != rid
                    or dr["id"] != rid
                    or dr["design_id"] != design
                    or design in previous | designs
                ):
                    raise ValueError("Unmatched or overlapping designs")
                designs.add(design)
                group = (
                    ("development" if i in (0, 4) else "other")
                    if view == "replication"
                    else view
                )
                rows = evaluate(cr, dr, cp[i], dp[i], controls=controls)
                f.write(json.dumps(dict(id=rid, group=group, arms=rows)) + "\n")
                groups.setdefault(group, []).append(rows)
        previous.update(designs)
        for group, rows in groups.items():
            summary.extend(aggregate(group, rows))
        provenance[view] = {
            d: {f: sha(base / d / f) for f in ("raw.jsonl", "batch_protocol.json")}
            for d in (clean, damaged)
        }
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                limit=limit,
                geometry_controls=controls,
                source=sha(Path(__file__)),
                editor=sha(Path(__file__).with_name("repair_rectangular_panels.py")),
                views=provenance,
            ),
            indent=2,
        )
    )
    with (out / "aggregate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--geometry-controls", action="store_true")
    args = cli.parse_args()
    run(args.root, args.out, args.limit, args.geometry_controls)
