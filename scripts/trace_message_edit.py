"""Follow a pre-edit selected gather from generated curves to DXF and CPU XPBD."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from drape_alterations import replay_arm
from draw_port_stream import checked
from execute_message_edit import parent, replay
from predict_stitch_program import digest, read, record_json
from score_drape_alterations import load_arm
from seam_fragments import signature
from verify_boundary_lengths import export, triangulate

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig


def select(rows):
    # All fields below describe eligibility before the repeat and edited solves.
    eligible = [r for r in rows if r["status"] == "stable" and r["fresh"]]
    if not eligible:
        raise ValueError("No independent edit target")
    return min(
        eligible, key=lambda r: (not (r["complete"] and r["correct"]), r["rank"])
    )


def error(lines, op, ratio):
    a, b = [lines[tuple(k)] for k in op[1:3]]
    return round(1000 * seam_line_residual("gather", a, b, ratio))


def boundaries(p, ops, j, ref, out, stem, files):
    obj = {
        (k, i): e.length() for k, q in p.panels.items() for i, e in enumerate(q.edges)
    }
    path = out / (stem + ".dxf")
    target = ops[j]
    record = {"curve_um": error(obj, target, ref)}
    for name, fn in (
        ("dxf", lambda: export(p, ops, path)),
        ("rest", lambda: triangulate(p, 25.0)),
    ):
        try:
            lines, issues, warnings = fn()
            record[name + "_um"] = error(lines, target, ref)
            record[name + "_issues"] = len(issues)
            record[name + "_warnings"] = warnings
            record[name + "_ok"] = int(not issues)
        except (ArithmeticError, RuntimeError, ValueError, KeyError) as e:
            record[name + "_ok"] = 0
            record[name + "_failure"] = type(e).__name__
        if name == "dxf" and path.exists():
            files[path.name] = digest(path)
    return record


def count(p, ops, j, ref, stem, body, cfg, out, files, stamp):
    if pair(*ops[j][1:3]) != pair(p.stitches[j].a, p.stitches[j].b):
        raise ValueError("Simulation order changed")
    source = out / (stem + "_source.json")
    record_json(
        source,
        json.loads(
            compact(
                {
                    "source": stamp,
                    "pattern": p.to_json(),
                    "instructions": ops,
                    "target": j,
                }
            )
        ),
    )
    files[source.name] = digest(source)
    metrics = boundaries(p, ops, j, ref, out, stem, files)
    name = replay_arm(p, body, cfg, out, stem, stamp, files)
    result = load_arm(out, files, stamp, name, body)
    if result is None:
        metrics["simulation"] = 0
    else:
        states = result["states"]
        metrics.update(
            simulation=1,
            static=result["static"],
            frames=result["frames"],
            vertices=result["vertices"],
        )
        for k, v in states.items():
            metrics[k + "_intersection"] = int(v["nonlocal_pairs"])
            metrics[k + "_gap_um"] = round(1000 * v["gap_mean"][j])
            metrics[k + "_inside"] = v["inside"]
        metrics["drop_um"] = round(
            1000 * (states["start"]["top"] - states["final"]["top"])
        )
    return metrics


def run(root, out, first):
    names = {
        "messages_draw": "draw_edge_messages",
        "amount_edit": "edit_message_amount",
        "execute_edit": "execute_message_edit",
        "audit_edit": "audit_message_edit",
    }
    files_in = {k: inputs(root / k, "all", v)[1] for k, v in names.items()}
    selected = select(
        [
            checked(root / "audit_edit", files_in["audit_edit"], i)
            for i in range(113, 501)
        ]
    )
    i = selected["rank"]
    file = f"case_{i:03d}.json"
    d, e, v, a = [checked(root / k, f, i) for k, f in files_in.items()]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and a == selected
        and all(
            row["input"] == files_in[k][file]
            for row, k in zip((e, v, a), list(names)[:3], strict=True)
        )
    ):
        raise ValueError("Unpaired source")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    if cfg.closed_seams or cfg.zero_gravity_frames != 40:
        raise ValueError("Configuration drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        json.loads(
            compact(
                {
                    "code": digest(Path(__file__)),
                    "helpers": signature(
                        (
                            "draw_port_stream",
                            "drape_alterations",
                            "diagnose_assembly_stages",
                            "execute_message_edit",
                            "score_drape_alterations",
                            "verify_boundary_lengths",
                            "audit_boundary_lengths",
                            "trace_generated_assembly",
                        )
                    ),
                    "modules": {
                        k: digest(Path("sewable") / (k + ".py"))
                        for k in (
                            "pipeline/xpbd",
                            "pipeline/xpbd_warp",
                            "pipeline/mesh",
                            "pipeline/place",
                            "pipeline/body",
                            "compile/compiler",
                            "compile/dxf",
                        )
                    },
                    "source": {k: digest(root / k / "all/done.json") for k in names},
                    "rank": i,
                    "configuration": cfg.to_dict(),
                    "spacing": 25,
                    "avatar": "procedural",
                }
            )
        ),
    )
    stamp = digest(out / "protocol.json")
    p, ops, j = parent(d, e)
    ref = a["amount"] * 1.05
    body = procedural_body()
    files = {}
    rows = []
    pilot = None if first else inputs(out, "first", "trace_message_edit")[1]
    for arm in ("parent",) if first else ("parent", "repeat", "edit"):
        q = p if arm == "parent" else replay(p, v["steps"][arm])
        edited = ops.copy()
        if arm == "edit":
            edited[j] = e["target"]
        if q is None:
            metrics = {"simulation": 0}
        elif pilot and arm == "parent":
            for k, h in pilot.items():
                if k.startswith("parent"):
                    if digest(out / k) != h:
                        raise ValueError("Changed parent")
                    files[k] = h
            metrics = read(out / "parent_metrics.json")
        else:
            metrics = count(q, edited, j, ref, arm, body, cfg, out, files, stamp)
            if arm != "parent" and metrics["curve_um"] != a["methods"][arm]["error_um"]:
                raise ValueError("Independent residual changed")
            f = arm + "_metrics.json"
            record_json(out / f, metrics)
            files[f] = digest(out / f)
        rows.append(
            dict(
                method=arm, n=1, complete=a["complete"], correct=a["correct"], **metrics
            )
        )
    keys = list(dict.fromkeys(k for r in rows for k in r))
    finish(
        out,
        "first" if first else "all",
        files,
        {"scores.csv": [{k: r.get(k, "") for k in keys} for r in rows]},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
