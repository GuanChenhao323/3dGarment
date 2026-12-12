"""Seal centroid-preserving generation controls before checking any reference geometry."""

import argparse
import json
from pathlib import Path

from limit_vertex_motion import bounded
from predict_repair_head import motion
from predict_stitch_program import digest, read, record_json
from score_anonymous import inventory
from score_coupled_images import cohort
from score_repair_head import (
    ARMS,
    fixed,
    grade_one,
    summarize,
    summarize_fixed,
    validate,
)
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact


def project(d, proposal):
    if d["rank"] != proposal["rank"]:
        raise ValueError("Shuffled stream")
    if proposal["status"] != "ok":
        return {"rank": d["rank"], "status": proposal["status"]}
    if motion(d["geometry"], proposal["geometry"]) != {
        k: proposal[k] for k in ("mean_vertex_um", "max_vertex_um")
    }:
        raise ValueError("Changed source movement")
    g = bounded(d["geometry"], proposal["geometry"])
    row = dict(rank=d["rank"], status="ok", geometry=g, **motion(d["geometry"], g))
    try:
        parse_output(compact(g), "geometry")
    except ERRORS as exc:
        row.update(status="generation_rejected", reason=str(exc))
    return row


def seal(serial, pred, out):
    spec = read(serial / "protocol.json")
    info = read(pred / "sealed.json")
    if info["input"] != digest(serial / "protocol.json") or info["code"] != digest(
        Path(__file__).with_name("predict_repair_head.py")
    ):
        raise ValueError("Unverified drawing")
    source = "program/legal/draw.json"
    if digest(serial / source) != spec["files"][source]:
        raise ValueError("Unverified original")
    drawings = read(serial / source)
    files = {}
    for a in ARMS:
        f = pred / (a + ".json")
        if digest(f) != info["files"][a]:
            raise ValueError("Invalid arm")
        rows = [project(d, v) for d, v in zip(drawings, read(f), strict=True)]
        path = out / f.name
        record_json(path, rows)
        files[a] = digest(path)
        print(a, len(rows), sum(r["status"] == "ok" for r in rows), flush=True)
    record_json(
        out / "sealed.json",
        {
            "code": digest(Path(__file__)),
            "project": digest(Path(__file__).with_name("limit_vertex_motion.py")),
            "files": files,
            "input": digest(pred / "sealed.json"),
            "radius_mm": 10,
        },
    )


def run(paired, refs, serial, grade, pred, out, mode, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(parents=True, exist_ok=True)
    if mode == "seal":
        if first:
            raise ValueError("Seal the full population")
        return seal(serial, pred, out)
    spec = read(out / "sealed.json")
    if (
        spec["input"] != digest(pred / "sealed.json")
        or spec["code"] != digest(Path(__file__))
        or spec["project"] != digest(Path(__file__).with_name("limit_vertex_motion.py"))
    ):
        raise ValueError("Wrong projection")
    stream, _, n = validate(serial, grade, pred)
    drafts = {}
    for a in ARMS:
        path = out / (a + ".json")
        if digest(path) != spec["files"][a]:
            raise ValueError("Broken seal")
        drafts[a] = read(path)
        if len(drafts[a]) != n:
            raise ValueError("Missing predictions")
    meta = read(grade / "protocol.json")
    if (
        read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or meta["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Inconsistent validation")
    cases = cohort(paired, refs)[:n]
    train, keys = inventory(paired, n == 32)
    if len({c["design_id"] for c in cases} - train) != n:
        raise ValueError("Leakage")
    record_json(
        out / "protocol.json",
        {
            "control": digest(grade / "protocol.json"),
            "sealed": digest(out / "sealed.json"),
            "helpers": signature(
                (
                    "score_repair_head",
                    "score_anonymous",
                    "score_incidence_rules",
                    "rematch_coupled_images",
                    "seam_reach",
                    "solve_local_seam_graph",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        source = grade / f"case_{i:03d}.json"
        ctrl = read(source)
        if ctrl["rank"] != i or ctrl["unseen"] != int(
            contour_key(*structure(json.loads(c["geometry_text"]))) not in keys
        ):
            raise ValueError("Changed split")
        path = out / f"{mode}_{i:03d}.json"
        if not path.exists():
            d, r = stream[i - 1]
            inputs = {"original": d, **{a: drafts[a][i - 1] for a in ARMS}}
            row = (
                fixed(i, ctrl, inputs)
                if mode == "anchor"
                else grade_one(i, ctrl, inputs, r, c, keys)
            )
            row["source"] = digest(source)
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if (
            row["rank"] != i
            or row["source"] != digest(source)
            or row["unseen"] != ctrl["unseen"]
        ):
            raise ValueError("Invalid resume")
        row.pop("paths", None)
        rows.append(row)
        if i % 10 == 0:
            print(mode, i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    if mode == "anchor":
        write(folder / "anchor.csv", summarize_fixed(rows))
    else:
        summary, contrasts = summarize(rows)
        write(folder / "summary.csv", summary)
        write(folder / "contrasts.csv", contrasts)
    print("complete", mode, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("seal", "anchor", "case"))
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
