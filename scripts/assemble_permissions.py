"""Simulate the four parents and all new approved proposals on the CPU."""

import argparse
import json
from pathlib import Path

from assemble_image_edits import row, verify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from screen_panel_edits import resize
from seam_fragments import signature
from trace_generated_assembly import assemble
from transfer_permissions import SOURCES, table

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig


def task(p, body, cfg, out, source, first, published):
    dest = out / "result.json"
    archive = out / "trajectory.npz"
    if not dest.exists():
        if published:
            raise ValueError("Missing run")
        out.mkdir(exist_ok=True, parents=True)
        r = {"source": source, "dxf_pass": 1, "edit_pass": 1}
        try:
            r["xpbd"] = assemble(p, body, cfg, 25.0, archive)
            r["hits"] = verify(p, archive, cfg)
        except (ArithmeticError, RuntimeError, ValueError) as e:
            if first:
                raise
            r["error"] = str(e)
        record_json(dest, json.loads(compact(r)))
    data = read(dest)
    if data["source"] != source:
        raise ValueError("Wrong source")
    if "xpbd" in data:
        if data["xpbd"]["sha256"] != digest(archive):
            raise ValueError("Changed trajectory")
        if (
            published
            and "error" not in data
            and data["hits"] != json.loads(compact(verify(p, archive, cfg)))
        ):
            raise ValueError("Changed intersections")
    return data


def run(root, first, published):
    private(root)
    path = root / "transfer_permissions/all.json"
    original = read(path)
    m = original["meta"]
    if (
        m["code"] != digest(Path("scripts/transfer_permissions.py"))
        or m["helpers"] != signature(m["helpers"])
        or table(original["rows"])
        != Path("reports/transfer_permissions.csv").read_bytes()
    ):
        raise ValueError("Changed conversions")
    src = {k: inputs(root / k, "all", s)[1] for k, s in SOURCES.items()}
    if any(digest(root / k / "all/done.json") != v for k, v in m["sources"].items()):
        raise ValueError("Changed cohort")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    out = root / "assembly_permissions_240"
    out.mkdir(exist_ok=True)
    protocol = out / "protocol.json"
    meta = {
        "code": digest(Path(__file__)),
        "input": digest(path),
        "helpers": signature(
            (
                "assemble_image_edits",
                "diagnose_assembly_stages",
                "trace_generated_assembly",
                "screen_panel_edits",
            )
        ),
        "config": cfg.to_dict(),
        "avatar": "procedural",
        "mesh_mm": 25,
        "components": {
            s: digest(Path("sewable/pipeline") / (s + ".py"))
            for s in ("mesh", "body", "place", "xpbd_warp", "xpbd")
        },
    }
    record_json(protocol, json.loads(compact(meta)))
    output = []
    for j, group in enumerate(original["rows"], 1):
        i = group["rank"]
        if any(f[f"case_{i:03d}.json"] != group["input"][k] for k, f in src.items()):
            raise ValueError("Mismatched row")
        b = checked(root / "draw", src["draw"], i)
        e = checked(root / "panel_screen", src["panel_screen"], i)["edits"]
        item = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
        p = restore(
            parse_output(compact(item["drawing"]["geometry"]), "geometry")[0],
            **item["solution"]["step"],
        )
        for step in [group["parent"], *group["edits"]]:
            if not step["dxf"]["ok"] or not step["rest"]["ok"]:
                raise ValueError("Changed transfer")
            idx = step.get("index")
            name = "parent" if idx is None else "edit_" + str(idx)
            q = p.copy()
            if idx is not None:
                a = e[idx]
                q = resize(p, a["panel"], a["axis"], a["sign"])
            info = task(
                q,
                body,
                cfg,
                out / str(i) / name,
                [digest(protocol), i, name],
                first,
                published,
            )
            z = row(j, name, info)
            output.append(z)
            print(j, name, z["frames"], z["nonlocal_final"], flush=True)
            if first:
                return
    if len(output) != 20:
        raise ValueError("Incomplete cohort")
    raw = render(output)
    summary = out / "summary.csv"
    if not published and not summary.exists():
        with summary.open("xb") as f:
            f.write(raw)
    if summary.read_bytes() != raw:
        raise ValueError("Changed summary")
    # Only pooled outcomes are public.
    print("complete", len(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
