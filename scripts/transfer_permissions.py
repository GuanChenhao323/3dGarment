"""Trace every additional edit approval and its parent through DXF and rest meshing."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_boundary_lengths import errors, failed
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from screen_panel_edits import keys, lengths, resize
from seam_fragments import signature
from verify_boundary_lengths import export, triangulate

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "edit_support": "grade_edit_support",
    "panel_screen": "screen_panel_edits",
    "draw": "draw_conditional_links",
    "joint_ease": "attach_joint_ease",
    "garments": "verify_conditional_links",
}


def inspect_lengths(lines, truth, ops, issues, warnings):
    vals = errors(lines, truth)
    bad = sorted(failed(vals))
    return {
        "issues": len(issues),
        "warnings": warnings,
        "over": bad,
        "max_um": round(1000 * max(vals)),
        "own_over": sorted(failed(errors(lines, ops))),
        "ok": int(not issues and not bad),
    }


def trace(p, truth, ops, out):
    if not truth or keys(ops) != keys(truth):
        raise ValueError("Incomplete match")
    refs = {v for t in keys(truth) for v in t}
    r = {
        "seams": len(truth),
        "curve": inspect_lengths(lengths(p, refs), truth, ops, [], 0),
    }
    if not r["curve"]["ok"]:
        raise ValueError("Invalid source curves")
    for stage in ("dxf", "rest"):
        try:
            if stage == "dxf":
                with TemporaryDirectory(dir=out) as folder:
                    data = export(p, ops, Path(folder) / "proposal.dxf")
            else:
                data = triangulate(p, 25.0)
            r[stage] = inspect_lengths(data[0], truth, ops, *data[1:])
        except (
            ValueError,
            KeyError,
            ArithmeticError,
            RuntimeError,
            AssertionError,
        ) as e:
            r[stage] = {"ok": 0, "failure": type(e).__name__}
    return r


def study(i, d, out):
    old = d["panel_screen"]["edits"]
    now = d["edit_support"]["edits"]
    b = d["draw"]
    owner = b["owners"]["joint"]
    entry = b["drawings"][owner]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    oracle = d["garments"]["proof"][owner]["initial"]["ops"]
    ops = expand(obj, d["joint_ease"]["policies"]["interval"])
    parent = trace(p, oracle, ops, out)
    edits = []
    for idx, (a, v) in enumerate(zip(old, now, strict=True)):
        if (
            a["allowed"] != v["allowed"]
            or a["approvals"]["separate"] != v["approvals"]["separate"]
        ):
            raise ValueError("Mismatched proposals")
        if v["approvals"]["interval_main"] and not v["approvals"]["separate"]:
            if not a["allowed"] or a["cut"]:
                raise ValueError("Unexpected failure")
            q = resize(p, a["panel"], a["axis"], a["sign"])
            edits.append({"index": idx, **trace(q, oracle, ops, out)})
    return {"rank": i, "parent": parent, "edits": edits}


def table(rows):
    data = []
    for kind in ("parent", "edits"):
        selected = [
            (r["parent"], z)
            for r in rows
            for z in ([r["parent"]] if kind == "parent" else r["edits"])
        ]
        for stage in ("curve", "dxf", "rest"):
            values = [z[stage] for _, z in selected]
            new = old = 0
            for parent, edit in selected:
                a = parent[stage]
                b = edit[stage]
                if "over" in a and "over" in b:
                    new += len(set(b["over"]) - set(a["over"]))
                    old += len(set(b["over"]) & set(a["over"]))
            data.append(
                {
                    "kind": kind,
                    "stage": stage,
                    "n": len(selected),
                    "seams": sum(e["seams"] for _, e in selected),
                    "failed": sum("failure" in s for s in values),
                    "invalid": sum(bool(s.get("issues")) for s in values),
                    "warnings": sum(s.get("warnings", 0) for s in values),
                    "over": sum(len(s.get("over", [])) for s in values),
                    "in_parent": old,
                    "new": new,
                    "peak_um": max(s.get("max_um", 0) for s in values),
                    "own_over": sum(len(s.get("own_over", [])) for s in values),
                    "pass": sum(s["ok"] for s in values),
                    "both": sum(e["dxf"]["ok"] * e["rest"]["ok"] for _, e in selected),
                }
            )
    return render(data)


def run(root, first, published):
    private(root)
    out = root / "transfer_permissions"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["edit_support"][0]
    a = src["panel_screen"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if any(hashes[k] != v for k, v in m["sources"].items() if k in hashes) or any(
        hashes[k] != v for k, v in a["sources"].items() if k in hashes
    ):
        raise ValueError("Changed source")
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "sources": hashes,
        "helpers": signature(
            (
                *SOURCES.values(),
                "verify_boundary_lengths",
                "audit_boundary_lengths",
                "trace_generated_assembly",
            )
        ),
    }
    data = []
    for i in range(1, 501):
        item = checked(root / "edit_support", src["edit_support"][1], i)
        if not any(
            e["approvals"]["interval_main"] and not e["approvals"]["separate"]
            for e in item["edits"]
        ):
            continue
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        for key in ("edit_support", "panel_screen"):
            if any(sig[k] != v for k, v in d[key]["input"].items() if k in sig):
                raise ValueError("Unpaired edit")
        data.append({**study(i, d, out), "input": sig})
        if first:
            break
    if not first and (len(data), sum(len(r["edits"]) for r in data)) != (4, 16):
        raise ValueError("Missing edits")
    if not data:
        raise ValueError("No pilot")
    record_json(out / "pilot.json", {"meta": meta, "row": data[0]})
    if not first:
        record_json(out / "all.json", {"meta": meta, "rows": data})
    raw = table(data)
    if published and Path("reports/transfer_permissions.csv").read_bytes() != raw:
        raise ValueError("Changed transfer")
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
